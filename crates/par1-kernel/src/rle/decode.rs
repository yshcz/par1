//! Decoder of the Parquet RLE / bit-packing hybrid encoding.
//!
//! [`HybridDecoder::next_run`] hands out the stream run by run, so that callers can
//! turn RLE runs into fills; the batch methods decode, skip and validate values on
//! top of it, and [`crate::dict::gather`] decodes dictionary indices straight to
//! the values they select. Every method follows the
//! [decoding contract](crate#decoding-contract); after an error the decoder is at
//! an unspecified position.
//!
//! Behaviour on inputs the format does not allow, chosen so that nothing a writer is
//! known to produce fails:
//!
//! - A bit-packed run declares whole groups of 8 values, and so may announce more
//!   values than remain; a read past the values the caller expects reads padding.
//! - A bit-packed run whose bytes end before its declared groups do (some writers
//!   omit the bytes of the padding) holds the values whose bits are all present.
//! - A run header of 0 (an RLE run of length 0) ends the stream, as in arrow-rs and
//!   Arrow C++: fastparquet pads pages with zeros. Bit-packed runs of 0 groups are
//!   skipped; each consumes its header byte, so the decoder always progresses.
//! - Run headers above `u32::MAX` (run lengths above the `2^31 - 1` that the format
//!   allows), varints longer than 10 bytes, RLE values wider than the bit width,
//!   and bit widths above 32 are errors.
//!
//! A run header of 5 bytes stands for up to `2^31 - 1` values, and a bit-packed run
//! of bit width 0 for 8 times as many, so the number of values of a stream is not
//! bounded by its length: callers bound the counts they ask for by their batch
//! size.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBuilder;

use crate::bitpack::{BitPackedSlice, Lane, low_bits};

/// Run yielded by [`HybridDecoder::for_each_narrow_run`], distinguishing
/// group-aligned bit-packed slices (`offset == 0`) from residual shifted runs.
#[derive(Clone, Copy)]
pub(crate) enum NarrowRun<'a> {
    Rle {
        value: u32,
        len: usize,
    },
    PackedAligned {
        data: BitPackedSlice<'a>,
        len: usize,
    },
    Packed {
        data: BitPackedSlice<'a>,
        offset: usize,
        len: usize,
    },
}

/// The next values of a hybrid stream, as handed out by [`HybridDecoder::next_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Run<'a> {
    /// `len` copies of `value`. A bit-packed run of bit width 0 is one of these,
    /// of zeros.
    Rle {
        /// Repeated value of the run.
        value: u32,
        /// The number of copies, at least 1.
        len: usize,
    },
    /// The values `offset..offset + len` of the values packed LSB-first in `data`,
    /// at the decoder's bit width (at least 1) each, as [`crate::bitpack::unpack`]
    /// reads them.
    ///
    /// `offset` is below 8, so at bit width 1 `data.data()` is a bitmap and
    /// `offset` a bit offset into it. `data.data()` holds exactly the bytes up
    /// to the last value's last bit (`ceil((offset + len) * bit_width / 8)`),
    /// while `data.stream()` carries any trailing slack bytes from the same
    /// input stream for SIMD overreads.
    BitPacked {
        /// The packed bytes (plus trailing stream slack), starting at the group
        /// of 8 values holding the first.
        data: BitPackedSlice<'a>,
        /// The position of the first value in `data`.
        offset: usize,
        /// The number of values, at least 1.
        len: usize,
    },
}

impl Run<'_> {
    /// Number of values in this run.
    pub fn len(&self) -> usize {
        match *self {
            Self::Rle { len, .. } | Self::BitPacked { len, .. } => len,
        }
    }

    /// Whether the run holds no values; never true for a run handed out by
    /// [`HybridDecoder::next_run`].
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A receiver of values of 1 bit, as [`HybridDecoder::for_each_bit_run`]
/// hands them out.
pub(crate) trait BitRuns {
    /// `len` copies of `value`.
    fn fill(&mut self, value: bool, len: usize);
    /// The bits `offset..offset + len` of `data`, a bitmap that may go on
    /// past them.
    fn bits(&mut self, data: &[u8], offset: usize, len: usize);
}

/// Decoder of a stream of values in the RLE / bit-packing hybrid encoding, without
/// length prefix, at a fixed bit width of at most 32.
///
/// A few bytes of the stream stand for up to `2^34` values, so the caller bounds
/// the counts it asks for by its batch size.
#[derive(Debug, Clone)]
pub struct HybridDecoder<'a> {
    /// The bytes after the current run.
    data: &'a [u8],
    bit_width: u8,
    /// Values left in the current RLE run.
    rle_left: usize,
    rle_value: u32,
    /// The present bytes of the current bit-packed run, the position of its next
    /// value, and the number of its values left, all of whose bits are in `packed`.
    packed: &'a [u8],
    /// The stream from the start of the current bit-packed run on: `packed`
    /// and the bytes after it.
    packed_stream: &'a [u8],
    packed_pos: usize,
    packed_left: usize,
}

#[cold]
fn eof(what: &str) -> ParquetError {
    ParquetError::eof_fmt(format_args!("RLE / bit-packed stream ends before {what}"))
}

#[cold]
fn value_too_wide(value: u32, bit_width: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "RLE run value {value} exceeds bit width {bit_width}"
    ))
}

fn eof_values(n: usize) -> ParquetError {
    eof(&format!("{n} values"))
}

#[cold]
#[inline(never)]
fn bit_width_exceeds(bit_width: u8, max_width: u8) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "bit width {bit_width} exceeds {max_width} bits"
    ))
}

/// Splits a block of the RLE / bit-packing hybrid encoding behind its 4-byte
/// little-endian length off the front of `data`: returns the block, without the
/// length, and the bytes after it. `what` names the block in errors.
pub(crate) fn split_length_prefixed<'a>(
    data: &'a [u8],
    what: &str,
) -> Result<(&'a [u8], &'a [u8])> {
    let Some((len, rest)) = data.split_first_chunk::<4>() else {
        return Err(ParquetError::eof_fmt(format_args!(
            "page ends before the length of its {what}"
        )));
    };

    let len = u32::from_le_bytes(*len);
    usize::try_from(len)
        .ok()
        .and_then(|len| rest.split_at_checked(len))
        .ok_or_else(|| {
            ParquetError::eof_fmt(format_args!(
                "{what} of {len} bytes overrun the {} bytes of the page",
                rest.len()
            ))
        })
}

impl<'a> HybridDecoder<'a> {
    /// A decoder of the stream `data` of values of `bit_width` bits.
    pub fn new(data: &'a [u8], bit_width: u8) -> Result<Self> {
        if bit_width > 32 {
            return Err(ParquetError::general_fmt(format_args!(
                "invalid RLE bit width {bit_width}"
            )));
        }

        // Bit positions within `data` must fit in `usize`
        if data.len() > usize::MAX / 8 {
            return Err(ParquetError::general("RLE stream too long"));
        }

        Ok(Self {
            data,
            bit_width,
            rle_left: 0,
            rle_value: 0,
            packed: &[],
            packed_stream: &[],
            packed_pos: 0,
            packed_left: 0,
        })
    }

    /// A decoder of the dictionary indices of the values section `data` of an
    /// `RLE_DICTIONARY` or `PLAIN_DICTIONARY` data page: a byte of bit width,
    /// then the stream. An empty section, as some writers leave in a page of
    /// nulls only, holds no indices.
    pub fn dictionary_indices(data: &'a [u8]) -> Result<Self> {
        match data.split_first() {
            Some((&bit_width, stream)) => Self::new(stream, bit_width),
            None => Self::new(&[], 0),
        }
    }

    /// Bit width of each encoded value in this stream.
    pub fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Reads a multi-byte ULEB128 run header (first byte has bit 7 set).
    #[inline(never)]
    fn read_long_header(&mut self) -> Result<u32> {
        let mut v = 0u64;
        for (i, &b) in self.data.iter().take(10).enumerate() {
            if i == 9 && b > 1 {
                break;
            }

            v |= u64::from(b & 0x7F) << (7 * i);

            if b & 0x80 == 0 {
                self.data = self.data.get(i + 1..).unwrap_or_default();
                return u32::try_from(v).map_err(|_| {
                    ParquetError::general_fmt(format_args!("RLE run header {v} exceeds u32"))
                });
            }
        }

        if self.data.len() < 10 && self.data.iter().all(|&b| b & 0x80 != 0) {
            Err(eof("a run header ends"))
        } else {
            Err(ParquetError::general("RLE run header overflows u64"))
        }
    }

    /// Starts the next run, or returns `false` at the end of the stream.
    #[inline(always)]
    fn load_run(&mut self) -> Result<bool> {
        let Some((&first, after_first)) = self.data.split_first() else {
            return Ok(false);
        };

        let header = if first & 0x80 == 0 {
            self.data = after_first;
            u32::from(first)
        } else {
            self.read_long_header()?
        };

        if header == 0 {
            self.data = &[];
            return Ok(false);
        }

        // At most `2^31 - 1` groups or values, so no product below overflows
        let count = u64::from(header >> 1);
        let bw = self.bit_width;

        if header & 1 != 0 {
            let w = u64::from(bw);
            let declared = count * w;
            if bw != 0 && declared <= self.data.len() as u64 {
                let avail = declared as usize;
                let (packed, rest) = self.data.split_at(avail);
                self.packed_stream = self.data;
                self.packed = packed;
                self.data = rest;
                self.packed_pos = 0;
                self.packed_left = usize::try_from(count * 8).unwrap_or(usize::MAX);
                return Ok(true);
            }
            return Ok(self.load_bitpacked_slow(count, w));
        }

        if bw <= 8 {
            let value = if bw == 0 {
                0
            } else {
                let Some((&byte, rest)) = self.data.split_first() else {
                    return Err(eof("an RLE run value ends"));
                };
                let value = u32::from(byte);
                if bw < 8 && value >= (1u32 << bw) {
                    return Err(value_too_wide(value, bw));
                }
                self.data = rest;
                value
            };
            self.rle_value = value;
            self.rle_left = usize::try_from(count).unwrap_or(usize::MAX);
            return Ok(true);
        }

        self.load_rle_wide(count)
    }

    /// Cold fallback for bit-packed runs of width 0 or runs truncated before
    /// their declared byte length.
    #[cold]
    #[inline(never)]
    fn load_bitpacked_slow(&mut self, count: u64, w: u64) -> bool {
        if w == 0 {
            // No payload: every declared value is present, and a zero.
            self.rle_value = 0;
            self.rle_left = usize::try_from(count * 8).unwrap_or(usize::MAX);
            return true;
        }
        let avail = self.data.len();
        let values = (avail as u64 * 8 / w).min(count * 8);
        self.packed_stream = self.data;
        self.packed = self.data;
        self.data = &[];
        self.packed_pos = 0;
        self.packed_left = usize::try_from(values).unwrap_or(usize::MAX);
        true
    }

    /// Out-of-line RLE payload loader for `bit_width > 8` (`2..=4` bytes).
    #[inline(never)]
    fn load_rle_wide(&mut self, count: u64) -> Result<bool> {
        let nb = self.bit_width.div_ceil(8) as usize;
        let Some((bytes, rest)) = self.data.split_at_checked(nb) else {
            return Err(eof("an RLE run value ends"));
        };
        let value = match bytes {
            [b0, b1] => u32::from(u16::from_le_bytes([*b0, *b1])),
            [b0, b1, b2] => u32::from_le_bytes([*b0, *b1, *b2, 0]),
            [b0, b1, b2, b3] => u32::from_le_bytes([*b0, *b1, *b2, *b3]),
            _ => unreachable!("bit_width in 9..=32 implies 2..=4 bytes"),
        };
        if u64::from(value) > low_bits(self.bit_width.into()) {
            return Err(value_too_wide(value, self.bit_width));
        }
        self.data = rest;
        self.rle_value = value;
        self.rle_left = usize::try_from(count).unwrap_or(usize::MAX);
        Ok(true)
    }

    /// Consumes and returns at most `max` values of the current run, starting the
    /// next run if the current one is exhausted, or `None` at the end of the
    /// stream.
    ///
    /// A `max` of 0 is an error, so that `None` always means the end. For a
    /// [`Run::BitPacked`] run, `data` carries both the exact run slice and any
    /// trailing slack bytes from the input stream.
    #[inline(always)]
    pub fn next_run(&mut self, max: usize) -> Result<Option<Run<'a>>> {
        if max == 0 {
            return Err(ParquetError::invalid_input("next run of at most 0 values"));
        }

        loop {
            if self.rle_left > 0 {
                let len = max.min(self.rle_left);
                self.rle_left -= len;
                let run = Run::Rle {
                    value: self.rle_value,
                    len,
                };
                return Ok(Some(run));
            }

            if self.packed_left > 0 {
                let len = max.min(self.packed_left);
                let w = self.bit_width as usize;
                let pos = self.packed_pos;

                // In bounds and without overflow: the bits of the run's values are
                // all in `packed`, whose length in bits fits in `usize`.
                let start = pos / 8 * w;
                let end = ((pos + len) * w).div_ceil(8);
                if end > self.packed.len() {
                    return Err(eof("a bit-packed run ends"));
                }

                // `packed` is the front of `packed_stream`, so `start <= end <= packed.len() <= packed_stream.len()`.
                let stream = &self.packed_stream[start..];
                let data = BitPackedSlice::from_stream(stream, end - start);
                self.packed_pos += len;
                self.packed_left -= len;
                let run = Run::BitPacked {
                    data,
                    offset: pos % 8,
                    len,
                };
                return Ok(Some(run));
            }

            if !self.load_run()? {
                return Ok(None);
            }
        }
    }

    /// Consumes up to `n` values from a constant narrow bit width (`W = 1..=8`),
    /// returning `Ok(true)` if all `n` values were emitted or `Ok(false)` if the
    /// stream ended early. Keeps the remaining slice cursor in locals across
    /// completed runs so callers that specialize on `W` avoid per-run struct
    /// reloads, division/ceil checks, and out-of-line 2-byte header decoding.
    #[inline(always)]
    pub(crate) fn for_each_narrow_run<const W: usize>(
        &mut self,
        n: usize,
        mut emit: impl FnMut(NarrowRun<'a>) -> Result<()>,
    ) -> Result<bool> {
        const { assert!(W >= 1 && W <= 8) };
        debug_assert_eq!(self.bit_width as usize, W);
        let mut left = n;
        if left == 0 {
            return Ok(true);
        }
        if self.rle_left > 0 {
            let len = left.min(self.rle_left);
            self.rle_left -= len;
            emit(NarrowRun::Rle {
                value: self.rle_value,
                len,
            })?;
            left -= len;
            if left == 0 {
                return Ok(true);
            }
        }
        if self.packed_left > 0 {
            let Some(run) = self.next_run(left)? else {
                return Ok(false);
            };
            match run {
                Run::Rle { value, len } => {
                    emit(NarrowRun::Rle { value, len })?;
                    left -= len;
                }
                Run::BitPacked { data, offset, len } => {
                    if offset == 0 {
                        emit(NarrowRun::PackedAligned { data, len })?;
                    } else {
                        emit(NarrowRun::Packed { data, offset, len })?;
                    }
                    left -= len;
                }
            }
            if left == 0 {
                return Ok(true);
            }
        }

        let mut data = self.data;
        while left > 0 {
            let Some((&first, after_first)) = data.split_first() else {
                self.data = data;
                return Ok(false);
            };
            let header = if first & 0x80 == 0 {
                data = after_first;
                u32::from(first)
            } else if let Some((&second, after_second)) = after_first.split_first()
                && second & 0x80 == 0
            {
                data = after_second;
                u32::from(first & 0x7f) | (u32::from(second) << 7)
            } else {
                self.data = data;
                let h = self.read_long_header()?;
                data = self.data;
                h
            };
            if header == 0 {
                self.data = &[];
                return Ok(false);
            }
            let count = u64::from(header >> 1);
            if header & 1 != 0 {
                let declared_u64 = count * W as u64;
                if declared_u64 <= data.len() as u64 {
                    let declared = declared_u64 as usize;
                    let values_u64 = count * 8;
                    if values_u64 <= left as u64 {
                        let len = values_u64 as usize;
                        let slice = BitPackedSlice::from_stream(data, declared);
                        data = &data[declared..];
                        if let Err(e) = emit(NarrowRun::PackedAligned { data: slice, len }) {
                            self.data = data;
                            return Err(e);
                        }
                        left -= len;
                        continue;
                    }
                    let (packed, rest) = data.split_at(declared);
                    self.packed_stream = data;
                    self.packed = packed;
                    self.data = rest;
                    self.packed_pos = left;
                    self.packed_left = usize::try_from(values_u64).unwrap_or(usize::MAX) - left;
                    let end = (left * W).div_ceil(8);
                    let slice = BitPackedSlice::from_stream(self.packed_stream, end);
                    emit(NarrowRun::PackedAligned {
                        data: slice,
                        len: left,
                    })?;
                    return Ok(true);
                }
                self.data = data;
                self.load_bitpacked_slow(count, W as u64);
                while left > 0 {
                    let Some(run) = self.next_run(left)? else {
                        return Ok(false);
                    };
                    match run {
                        Run::Rle { value, len } => {
                            emit(NarrowRun::Rle { value, len })?;
                            left -= len;
                        }
                        Run::BitPacked { data, offset, len } => {
                            emit(NarrowRun::Packed { data, offset, len })?;
                            left -= len;
                        }
                    }
                }
                return Ok(true);
            }

            let Some((&byte, rest)) = data.split_first() else {
                self.data = data;
                return Err(eof("an RLE run value ends"));
            };
            let value = u32::from(byte);
            if W < 8 && value >= (1u32 << W) {
                self.data = data;
                return Err(value_too_wide(value, W as u8));
            }
            data = rest;
            let count_usize = usize::try_from(count).unwrap_or(usize::MAX);
            let len = left.min(count_usize);
            if let Err(e) = emit(NarrowRun::Rle { value, len }) {
                self.data = data;
                return Err(e);
            }
            left -= len;
            if count_usize > len {
                self.data = data;
                self.rle_value = value;
                self.rle_left = count_usize - len;
                return Ok(true);
            }
        }
        self.data = data;
        Ok(true)
    }

    /// Consumes the next `n` values, of bit width 1, handing them to `to` in
    /// order, as runs of one value and as bits of the stream.
    ///
    /// [`Self::next_run`] in one loop over the run headers, which
    /// keeps the position in the stream in registers: the levels of a column
    /// with scattered nulls are mostly short runs.
    ///
    /// It repeats the run logic of [`Self::load_run`] at bit width 1 (the end
    /// at a header of 0, empty and cut bit-packed runs, the width of RLE
    /// values, the run left half-consumed); the test
    /// `bit_runs_agree_with_the_run_path` of the level decoder drives both
    /// over the same hostile streams.
    #[inline(always)]
    pub(crate) fn for_each_bit_run(&mut self, n: usize, to: &mut impl BitRuns) -> Result<()> {
        if self.bit_width != 1 {
            return Err(ParquetError::general_fmt(format_args!(
                "bit width {} is not 1",
                self.bit_width
            )));
        }

        let mut left = n;
        // The rest of a run already started
        while left > 0 && (self.rle_left > 0 || self.packed_left > 0) {
            let Some(run) = self.next_run(left)? else {
                return Err(eof_values(n));
            };
            match run {
                Run::Rle { value, len } => to.fill(value != 0, len),
                Run::BitPacked { data, offset, len } => to.bits(data.stream(), offset, len),
            }
            left -= run.len();
        }

        let mut data = self.data;
        while left > 0 {
            let header = match data.split_first() {
                Some((&b, rest)) if b & 0x80 == 0 => {
                    data = rest;
                    u32::from(b)
                }
                Some(_) => {
                    self.data = data;
                    let header = self.read_long_header()?;
                    data = self.data;
                    header
                }
                None => break,
            };
            // As in `load_run`: a header of 0 ends the stream
            if header == 0 {
                data = &[];
                break;
            }

            // As in `load_run`, a count that `usize` does not hold (on
            // targets narrower than 32 bits) is clamped
            let count = usize::try_from(header >> 1).unwrap_or(usize::MAX);
            if header & 1 == 1 {
                // `count` groups of 8 values of a byte each; those whose
                // bytes are present. `avail * 8` cannot overflow: `avail` is
                // at most the length of the stream, at most `usize::MAX / 8`
                // (checked in `new`)
                let avail = count.min(data.len());
                let (stream, values) = (data, avail * 8);
                data = data.get(avail..).unwrap_or_default();
                if values == 0 {
                    continue;
                }
                let k = values.min(left);
                to.bits(stream, 0, k);
                left -= k;
                if k < values {
                    self.packed_stream = stream;
                    self.packed = stream.get(..avail).unwrap_or_default();
                    self.packed_pos = k;
                    self.packed_left = values - k;
                }
            } else {
                let Some((&value, rest)) = data.split_first() else {
                    return Err(eof("an RLE run value ends"));
                };
                if value > 1 {
                    return Err(value_too_wide(value.into(), 1));
                }
                data = rest;
                let k = count.min(left);
                to.fill(value != 0, k);
                left -= k;
                if k < count {
                    self.rle_value = value.into();
                    self.rle_left = count - k;
                }
            }
        }

        self.data = data;
        if left > 0 {
            return Err(eof_values(n));
        }
        Ok(())
    }

    /// If the next value is in an RLE run, that run's value and number of values
    /// left. Starts the next run if the current one is exhausted, and consumes no
    /// value.
    pub fn peek_rle(&mut self) -> Result<Option<(u32, usize)>> {
        while self.rle_left == 0 && self.packed_left == 0 {
            if !self.load_run()? {
                return Ok(None);
            }
        }

        Ok((self.rle_left > 0).then_some((self.rle_value, self.rle_left)))
    }

    /// Peeks the next run of at most `max` values without consuming it.
    pub fn peek_run(&mut self, max: usize) -> Result<Option<Run<'a>>> {
        if max == 0 {
            return Err(ParquetError::invalid_input("peek run of at most 0 values"));
        }

        while self.rle_left == 0 && self.packed_left == 0 {
            if !self.load_run()? {
                return Ok(None);
            }
        }

        if self.rle_left > 0 {
            let len = max.min(self.rle_left);
            return Ok(Some(Run::Rle {
                value: self.rle_value,
                len,
            }));
        }

        let len = max.min(self.packed_left);
        let w = self.bit_width as usize;
        let pos = self.packed_pos;
        let start = pos / 8 * w;
        let end = ((pos + len) * w).div_ceil(8);
        if end > self.packed.len() {
            return Err(eof("a bit-packed run ends"));
        }

        let stream = &self.packed_stream[start..];
        let data = BitPackedSlice::from_stream(stream, end - start);
        Ok(Some(Run::BitPacked {
            data,
            offset: pos % 8,
            len,
        }))
    }

    /// Appends the next `n` values to `out`; fails if the stream holds fewer.
    pub fn decode(&mut self, n: usize, out: &mut Vec<u32>) -> Result<()> {
        self.decode_vec::<u32, false>(n, out, |_| Ok(()))
            .map(|_| ())
    }

    /// Appends the next `n` values to `out` and returns their maximum, 0 if `n` is 0.
    pub fn decode_max(&mut self, n: usize, out: &mut Vec<u32>) -> Result<u32> {
        self.decode_vec::<u32, true>(n, out, |_| Ok(()))
    }

    /// Appends the next `n` values to `out`, failing if one of them is not below
    /// `bound`, such as dictionary indices and the length of the dictionary.
    pub fn decode_checked(&mut self, n: usize, bound: u32, out: &mut Vec<u32>) -> Result<()> {
        self.decode_vec::<u32, true>(n, out, |max| {
            if n > 0 && max >= bound {
                return Err(ParquetError::general_fmt(format_args!(
                    "RLE value {max} out of bounds of {bound}"
                )));
            }
            Ok(())
        })
        .map(|_| ())
    }

    /// Appends the next `n` values, of a bit width of at most 8, to `out`.
    pub fn decode_u8(&mut self, n: usize, out: &mut Vec<u8>) -> Result<()> {
        self.decode_vec::<u8, false>(n, out, |_| Ok(())).map(|_| ())
    }

    /// Appends the next `n` values to `out` if `check` accepts their maximum
    /// (0 unless `MAX`), and returns it.
    #[inline]
    pub(crate) fn decode_vec<T: Lane, const MAX: bool>(
        &mut self,
        n: usize,
        out: &mut Vec<T>,
        check: impl FnOnce(u32) -> Result<()>,
    ) -> Result<u32> {
        if self.bit_width > T::MAX_WIDTH {
            return Err(bit_width_exceeds(self.bit_width, T::MAX_WIDTH));
        }
        struct DecodeFiller<'a, 'b, T: Lane, F, const MAX: bool> {
            decoder: &'b mut HybridDecoder<'a>,
            n: usize,
            check: F,
            _marker: std::marker::PhantomData<T>,
        }
        impl<T: Lane, F: FnOnce(u32) -> Result<()>, const MAX: bool>
            crate::buffers::InitFiller<T, u32, ParquetError> for DecodeFiller<'_, '_, T, F, MAX>
        {
            #[inline(always)]
            fn fill(self, cursor: &mut crate::buffers::InitCursor<'_, T>) -> Result<u32> {
                let max = self.decoder.decode_cursor::<T, MAX>(self.n, cursor)?;
                (self.check)(max)?;
                Ok(max)
            }
        }
        crate::buffers::try_extend_with_filler(
            out,
            n,
            DecodeFiller::<T, _, MAX> {
                decoder: self,
                n,
                check,
                _marker: std::marker::PhantomData,
            },
        )
    }

    /// Appends the next `n` values into `cursor`, returning their maximum if
    /// `MAX` (else at most it).
    #[inline(always)]
    pub(crate) fn decode_cursor<T: Lane, const MAX: bool>(
        &mut self,
        n: usize,
        cursor: &mut crate::buffers::InitCursor<'_, T>,
    ) -> Result<u32> {
        if self.bit_width > T::MAX_WIDTH {
            return Err(bit_width_exceeds(self.bit_width, T::MAX_WIDTH));
        }
        let mut max = 0;
        let mut left = n;
        while left > 0 {
            let Some(run) = self.next_run(left)? else {
                return Err(eof_values(n));
            };
            let k = run.len().min(left);
            match run {
                Run::Rle { value, .. } => {
                    cursor.write_fill(k, T::from_u32(value));
                    max = max.max(value);
                }
                Run::BitPacked { data, offset, .. } => {
                    let m = T::unpack_stream_cursor::<MAX>(self.bit_width, data, offset, cursor, k);
                    max = max.max(m);
                }
            }
            left -= k;
        }
        Ok(max)
    }

    /// Writes the next `dst.len()` `u32` values into `dst` and returns their maximum.
    #[inline]
    pub(crate) fn decode_u32_slice_max(&mut self, dst: &mut [u32]) -> Result<u32> {
        let n = dst.len();
        let mut max = 0;
        let mut rest = dst;
        while !rest.is_empty() {
            let Some(run) = self.next_run(rest.len())? else {
                return Err(eof_values(n));
            };
            let k = run.len().min(rest.len());
            let (d, tail) = std::mem::take(&mut rest).split_at_mut(k);
            match run {
                Run::Rle { value, .. } => {
                    d.fill(value);
                    max = max.max(value);
                }
                Run::BitPacked { data, offset, .. } => {
                    let m = crate::bitpack::unpack_stream_max(self.bit_width, data, offset, d);
                    max = max.max(m);
                }
            }
            rest = tail;
        }
        Ok(max)
    }

    /// Appends the next `n` values, of bit width 1, to `out` as bits, and returns how
    /// many are set.
    pub fn decode_bits(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        if self.bit_width != 1 {
            return Err(ParquetError::general_fmt(format_args!(
                "bit width {} is not 1",
                self.bit_width
            )));
        }

        out.try_reserve(n)?;
        let start = out.len();
        let r = self.append_bits(n, out);
        if r.is_err() {
            out.truncate(start);
        }
        r
    }

    fn append_bits(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        let mut ones = 0;
        let mut left = n;
        while left > 0 {
            let Some(run) = self.next_run(left)? else {
                return Err(eof_values(n));
            };

            match run {
                Run::Rle { value, len } => {
                    out.append_n(len, value != 0);
                    ones += if value != 0 { len } else { 0 };
                }
                Run::BitPacked { data, offset, len } => {
                    // `data.data()` holds the `ceil((offset + len) / 8)` bytes both need
                    let bytes = data.data();
                    out.append_packed_range(offset..offset + len, bytes);
                    ones += UnalignedBitChunk::new(bytes, offset, len).count_ones();
                }
            }

            left -= run.len();
        }

        Ok(ones)
    }

    /// Skips the next `n` values; bit-packed values are skipped without unpacking.
    pub fn skip(&mut self, n: usize) -> Result<()> {
        let mut left = n;
        while left > 0 {
            if self.rle_left > 0 {
                let k = left.min(self.rle_left);
                self.rle_left -= k;
                left -= k;
            } else if self.packed_left > 0 {
                let k = left.min(self.packed_left);
                self.packed_pos += k;
                self.packed_left -= k;
                left -= k;
            } else if !self.load_run()? {
                return Err(eof_values(n));
            }
        }

        Ok(())
    }
}

/// Lifetime-free cursor state for [`HybridDecoder`], storing byte offsets into
/// an external page buffer rather than borrowing `&'a [u8]`.
///
/// Bind to the backing buffer once per batch or extent via [`Self::bind`] or
/// [`Self::with_decoder`] so inner loops operate directly on borrowed slice
/// registers, then commit the updated cursor back on exit.
#[derive(Debug, Clone)]
pub struct HybridState {
    stream_start: usize,
    stream_end: usize,
    data_pos: usize,
    bit_width: u8,
    rle_left: usize,
    rle_value: u32,
    packed_start: usize,
    packed_len: usize,
    packed_pos: usize,
    packed_left: usize,
}

impl HybridState {
    /// Creates a state for the RLE / bit-packing hybrid stream at `buf[range]`
    /// with values of `bit_width` bits.
    pub fn new(buf: &[u8], range: Range<usize>, bit_width: u8) -> Result<Self> {
        let Some(stream) = buf.get(range.clone()) else {
            return Err(ParquetError::eof_fmt(format_args!(
                "RLE stream range {}..{} out of bounds for {} bytes",
                range.start,
                range.end,
                buf.len()
            )));
        };
        let dec = HybridDecoder::new(stream, bit_width)?;
        let stream_len = stream.len();
        Ok(Self {
            stream_start: range.start,
            stream_end: range.end,
            data_pos: stream_len - dec.data.len(),
            bit_width: dec.bit_width,
            rle_left: dec.rle_left,
            rle_value: dec.rle_value,
            packed_start: stream_len - dec.packed_stream.len(),
            packed_len: dec.packed.len(),
            packed_pos: dec.packed_pos,
            packed_left: dec.packed_left,
        })
    }

    /// Creates an empty hybrid stream state at `0..0` for `bit_width` bits.
    pub fn empty(bit_width: u8) -> Result<Self> {
        Self::new(&[], 0..0, bit_width)
    }

    /// Creates a state for the dictionary index stream at the start of
    /// `section`: a leading bit-width byte followed by the hybrid stream, or an
    /// empty stream when `section` is empty.
    pub fn dictionary_indices(section: &[u8]) -> Result<Self> {
        match section.first() {
            Some(&bit_width) => Self::new(section, 1..section.len(), bit_width),
            None => Self::empty(0),
        }
    }

    /// Bit width of each encoded value in this stream.
    #[inline(always)]
    pub fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Binds this cursor state to its owning `buf`, returning a live
    /// [`HybridDecoder`] over `buf[stream_start..stream_end]`.
    #[inline(always)]
    pub fn bind<'a>(&self, buf: &'a [u8]) -> HybridDecoder<'a> {
        let stream = &buf[self.stream_start..self.stream_end];
        let data = &stream[self.data_pos..];
        let packed_stream = &stream[self.packed_start..];
        let packed = &packed_stream[..self.packed_len];
        HybridDecoder {
            data,
            bit_width: self.bit_width,
            rle_left: self.rle_left,
            rle_value: self.rle_value,
            packed,
            packed_stream,
            packed_pos: self.packed_pos,
            packed_left: self.packed_left,
        }
    }

    /// Writes the updated cursor position of `dec` back into `self`.
    #[inline(always)]
    pub fn commit(&mut self, dec: HybridDecoder<'_>) {
        let stream_len = self.stream_end - self.stream_start;
        self.data_pos = stream_len - dec.data.len();
        self.rle_left = dec.rle_left;
        self.rle_value = dec.rle_value;
        self.packed_start = stream_len - dec.packed_stream.len();
        self.packed_len = dec.packed.len();
        self.packed_pos = dec.packed_pos;
        self.packed_left = dec.packed_left;
    }

    /// Binds a live [`HybridDecoder`] over `buf`, runs `f`, and commits the
    /// updated cursor back into `self`.
    #[inline(always)]
    pub fn with_decoder<'a, R>(
        &mut self,
        buf: &'a [u8],
        f: impl FnOnce(&mut HybridDecoder<'a>) -> R,
    ) -> R {
        let mut dec = self.bind(buf);
        let res = f(&mut dec);
        self.commit(dec);
        res
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::rle::encode_hybrid;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use rand::prelude::*;

    fn max_value(bit_width: u8) -> u32 {
        low_bits(bit_width.into()) as u32
    }

    /// Random values: uniform, runs, or a mix of both.
    pub(crate) fn gen_values(rng: &mut StdRng, n: usize, bit_width: u8) -> Vec<u32> {
        let max = max_value(bit_width);
        let mut v = Vec::with_capacity(n);
        let kind = rng.random_range(0..4);
        while v.len() < n {
            let rem = n - v.len();
            let runs = match kind {
                0 => false,
                1 => true,
                _ => rng.random_bool(0.5),
            };

            if runs {
                let x = rng.random_range(0..=max);
                let len = rng.random_range(1..80).min(rem);
                v.extend(std::iter::repeat_n(x, len));
            } else {
                let len = rng.random_range(1..50).min(rem);
                v.extend((0..len).map(|_| rng.random_range(0..=max)));
            }
        }

        if kind == 3 && n > 0 {
            // Alternating extremes
            for (i, x) in v.iter_mut().enumerate() {
                *x = if i % 2 == 0 { 0 } else { max };
            }
        }

        v
    }

    fn encoded(values: &[u32], bit_width: u8) -> Vec<u8> {
        let mut out = Vec::new();
        encode_hybrid(values, bit_width, &mut out).unwrap();
        out
    }

    fn decode_all(data: &[u8], bit_width: u8, n: usize) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        HybridDecoder::new(data, bit_width)?.decode(n, &mut out)?;
        Ok(out)
    }

    /// Values of `data` through [`HybridDecoder::next_run`] with runs cut at `max`.
    fn by_runs(data: &[u8], bit_width: u8, max: usize) -> Vec<u32> {
        let mut dec = HybridDecoder::new(data, bit_width).unwrap();
        let mut out = Vec::new();
        while let Some(run) = dec.next_run(max).unwrap() {
            assert!(!run.is_empty() && run.len() <= max);
            match run {
                Run::Rle { value, len } => out.extend(std::iter::repeat_n(value, len)),
                Run::BitPacked { data, offset, len } => {
                    assert!(offset < 8);
                    assert_eq!(
                        Some(data.len()),
                        crate::bitpack::packed_len(offset + len, bit_width)
                    );
                    crate::bitpack::unpack(bit_width, data.data(), offset, len, &mut out).unwrap();
                }
            }
        }

        out
    }

    #[test]
    fn round_trip_all_widths() {
        let mut rng = StdRng::seed_from_u64(1);
        for bit_width in 0..=32u8 {
            // Under Miri up to a group of 8 and around one of 32
            let long = or_miri(
                vec![63, 64, 65, 503, 504, 505, 511, 512, 513, 3000],
                vec![31, 32, 33],
            );
            for n in lengths(0..=or_miri(40, 9)).into_iter().chain(long) {
                let values = gen_values(&mut rng, n, bit_width);
                let data = encoded(&values, bit_width);
                assert_eq!(
                    decode_all(&data, bit_width, n).unwrap(),
                    values,
                    "w={bit_width} n={n}"
                );

                let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
                let mut out = vec![];
                assert_eq!(
                    dec.decode_max(n, &mut out).unwrap(),
                    values.iter().copied().max().unwrap_or(0)
                );

                // Past the end: only the padding of the last group
                let all = by_runs(&data, bit_width, usize::MAX);
                assert_eq!(all[..n], values);
                assert!(all.len() < n + 8);
                let max = rng.random_range(1..20);
                assert_eq!(by_runs(&data, bit_width, max), all);

                if bit_width <= 8 {
                    let mut out = vec![9u8];
                    HybridDecoder::new(&data, bit_width)
                        .unwrap()
                        .decode_u8(n, &mut out)
                        .unwrap();
                    assert!(
                        out[1..]
                            .iter()
                            .zip(&values)
                            .all(|(&a, &b)| u32::from(a) == b)
                    );
                }
            }
        }
    }

    #[test]
    fn split_reads_and_skips() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..or_miri(600, 10) {
            let bit_width = rng.random_range(0..=32u8);
            let n = rng.random_range(0..or_miri(2000, 800));
            let values = gen_values(&mut rng, n, bit_width);
            let data = encoded(&values, bit_width);
            let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
            let mut pos = 0;
            let mut out = Vec::new();
            while pos < n {
                let k = match rng.random_range(0..3) {
                    0 => rng.random_range(1..10),
                    1 => rng.random_range(1..100),
                    _ => rng.random_range(1..700),
                }
                .min(n - pos);

                match rng.random_range(0..4) {
                    0 => dec.skip(k).unwrap(),
                    1 => {
                        let before = out.len();
                        let m = dec.decode_max(k, &mut out).unwrap();
                        assert_eq!(out[before..], values[pos..pos + k]);
                        assert_eq!(m, values[pos..pos + k].iter().copied().max().unwrap());
                    }
                    2 => {
                        let before = out.len();
                        dec.decode(k, &mut out).unwrap();
                        assert_eq!(out[before..], values[pos..pos + k]);
                    }
                    _ => {
                        let max = values[pos..pos + k].iter().copied().max().unwrap();
                        assert!(dec.clone().decode_checked(k, max, &mut Vec::new()).is_err());

                        if let Some(bound) = max.checked_add(1) {
                            dec.clone()
                                .decode_checked(k, bound, &mut Vec::new())
                                .unwrap();
                        }

                        dec.skip(k).unwrap();
                    }
                }

                pos += k;
            }

            // Past the last value, at most the padding of the last group
            let mut rest = Vec::new();
            while let Some(run) = dec.next_run(usize::MAX).unwrap() {
                rest.push(run.len());
            }
            assert!(rest.iter().sum::<usize>() < 8, "{rest:?}");
        }
    }

    /// A ULEB128 varint.
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn rle(out: &mut Vec<u8>, len: u64, value: u32, bit_width: u8) {
        varint(len << 1, out);
        out.extend_from_slice(&value.to_le_bytes()[..bit_width.div_ceil(8) as usize]);
    }

    fn packed(out: &mut Vec<u8>, values: &[u32], bit_width: u8) {
        let groups = values.len().div_ceil(8);
        varint(((groups as u64) << 1) | 1, out);
        let mut padded = values.to_vec();
        padded.resize(groups * 8, 0);
        let start = out.len();
        out.resize(start + groups * bit_width as usize, 0);
        for (i, &v) in padded.iter().enumerate() {
            for b in 0..bit_width as usize {
                let pos = i * bit_width as usize + b;
                out[start + pos / 8] |= (((v >> b) & 1) as u8) << (pos % 8);
            }
        }
    }

    #[test]
    fn hand_built_streams() {
        let mut rng = StdRng::seed_from_u64(3);
        for bit_width in 0..=32u8 {
            let max = max_value(bit_width);
            // RLE runs of odd lengths between bit-packed runs, back-to-back bit-packed
            // runs, zero-length runs, a long RLE run with a multi-byte header
            let mut data = Vec::new();
            let mut expected = Vec::new();
            for _ in 0..or_miri(30, 6) {
                match rng.random_range(0..5) {
                    0 | 1 => {
                        let len = rng.random_range(1..20);
                        let v = rng.random_range(0..=max);
                        rle(&mut data, len, v, bit_width);
                        expected.extend(std::iter::repeat_n(v, len as usize));
                    }
                    2 | 3 => {
                        let len = rng.random_range(1..4) * 8;
                        let v: Vec<u32> = (0..len).map(|_| rng.random_range(0..=max)).collect();
                        packed(&mut data, &v, bit_width);
                        expected.extend(v);
                    }
                    _ => varint(1, &mut data),
                }
            }

            let long = or_miri(100_000, 130);
            rle(&mut data, long, max, bit_width);
            expected.extend(std::iter::repeat_n(max, long as usize));
            assert_eq!(
                decode_all(&data, bit_width, expected.len()).unwrap(),
                expected
            );
            assert_eq!(by_runs(&data, bit_width, 7), expected);
            assert!(decode_all(&data, bit_width, expected.len() + 1).is_err());

            // A short final group: the stream ends after the last value's bytes
            let v: Vec<u32> = (0..13).map(|_| rng.random_range(0..=max)).collect();
            let mut data = Vec::new();
            packed(&mut data, &v, bit_width);
            let used = (13 * bit_width as usize).div_ceil(8);
            data.truncate(1 + used);
            assert_eq!(
                decode_all(&data, bit_width, 13).unwrap(),
                v,
                "w={bit_width}"
            );
            let present = match bit_width {
                0 => 16,
                w => (used * 8 / w as usize).min(16),
            };
            let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
            dec.skip(13).unwrap();
            dec.clone().decode(present - 13, &mut Vec::new()).unwrap();
            assert!(dec.decode(present - 12, &mut Vec::new()).is_err());

            // Truncated in the middle of a declared group
            if bit_width > 0 {
                data.truncate(1 + used - 1);
                assert!(decode_all(&data, bit_width, 13).is_err());
                assert_eq!(decode_all(&data, bit_width, 8).unwrap(), v[..8]);
            }
        }

        // Bit width 0: runs without payload
        let mut data = Vec::new();
        rle(&mut data, 5, 0, 0);
        varint((3 << 1) | 1, &mut data);
        assert_eq!(data, [10, 7]);
        assert_eq!(decode_all(&data, 0, 29).unwrap(), vec![0; 29]);
        assert!(decode_all(&data, 0, 30).is_err());
        assert_eq!(decode_all(&[], 0, 0).unwrap(), Vec::<u32>::new());
        assert!(decode_all(&[], 0, 1).is_err());
    }

    #[test]
    fn spec_example() {
        // The values 0 through 7 at bit width 3
        let data = [0b11, 0b1000_1000, 0b1100_0110, 0b1111_1010];
        assert_eq!(decode_all(&data, 3, 8).unwrap(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn decode_bits_matches_values() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..or_miri(300, 8) {
            let n = rng.random_range(0..1500);
            let values = gen_values(&mut rng, n, 1);
            let data = encoded(&values, 1);
            let mut dec = HybridDecoder::new(&data, 1).unwrap();
            let mut out = BitBuilder::new(0);
            let lead = rng.random_range(0..9);
            out.append_n(lead, true);
            let mut pos = 0;
            while pos < n {
                let k = rng.random_range(1..200).min(n - pos);
                let ones = dec.decode_bits(k, &mut out).unwrap();
                assert_eq!(ones, values[pos..pos + k].iter().sum::<u32>() as usize);
                pos += k;
            }

            let bits = out;
            assert_eq!(bits.len(), lead + n);
            assert!(
                bits.iter()
                    .skip(lead)
                    .zip(&values)
                    .all(|(b, &v)| b == (v == 1))
            );
        }

        let mut dec = HybridDecoder::new(&[2, 1], 2).unwrap();
        assert!(dec.decode_bits(1, &mut BitBuilder::new(0)).is_err());
    }

    #[test]
    fn bounds_are_checked() {
        let values = [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4];
        let data = encoded(&values, 3);
        let mut out = Vec::new();
        HybridDecoder::new(&data, 3)
            .unwrap()
            .decode_checked(11, 8, &mut out)
            .unwrap();
        assert_eq!(out, values);
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(11, 7, &mut out)
                .is_err()
        );
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(0, 0, &mut out)
                .is_ok()
        );

        let data = encoded(&[5; 20], 3);
        assert!(
            HybridDecoder::new(&data, 3)
                .unwrap()
                .decode_checked(20, 5, &mut out)
                .is_err()
        );
        HybridDecoder::new(&data, 3)
            .unwrap()
            .decode_checked(20, 6, &mut out)
            .unwrap();
    }

    #[test]
    fn malformed_headers() {
        assert!(HybridDecoder::new(&[], 33).is_err());

        // A varint that never ends, or overflows
        for len in 1..=12 {
            let data = vec![0xFF; len];
            assert!(decode_all(&data, 4, 1).is_err());
            let mut data = vec![0x80; len];
            data.push(0x02);
            let r = decode_all(&data, 4, 1);
            assert!(r.is_err(), "{len}");
        }

        // Run lengths beyond u32
        let mut data = Vec::new();
        varint(u64::from(u32::MAX) + 1, &mut data);
        data.push(0);
        assert!(decode_all(&data, 4, 1).is_err());

        // The largest run lengths the headers allow, but not the bytes behind them
        let mut data = Vec::new();
        varint(u64::from(u32::MAX), &mut data);
        assert!(decode_all(&data, 32, 1).is_err());
        let mut dec = HybridDecoder::new(&data, 0).unwrap();
        dec.skip(((1 << 31) - 1) * 8).unwrap();
        assert!(dec.skip(1).is_err());
        let mut data = Vec::new();
        varint(u64::from(u32::MAX - 1), &mut data);
        data.push(1);
        let mut dec = HybridDecoder::new(&data, 1).unwrap();
        dec.skip((1 << 31) - 2).unwrap();
        assert_eq!(
            dec.next_run(usize::MAX).unwrap(),
            Some(Run::Rle { value: 1, len: 1 })
        );
        assert_eq!(dec.next_run(usize::MAX).unwrap(), None);

        // RLE values wider than the bit width, and truncated values
        assert!(decode_all(&[2, 4], 2, 1).is_err());
        assert!(decode_all(&[2, 0xFF, 0x02], 9, 1).is_err());
        assert_eq!(decode_all(&[2, 0xFF, 0x01], 9, 1).unwrap(), [0x1FF]);
        assert_eq!(decode_all(&[2, 0xFF, 0x01], 10, 1).unwrap(), [0x1FF]);
        assert!(decode_all(&[2, 0xFF], 10, 1).is_err());
        assert!(decode_all(&[2, 0xFF, 0xFF, 0xFF], 32, 1).is_err());

        // Only zero-length runs
        let data = [1, 1, 1, 0, 2, 0];
        assert!(decode_all(&data, 0, 1).is_err());
        assert!(decode_all(&data, 8, 1).is_err());

        // Zero padding after the values ends the stream
        let mut data = encoded(&[3, 1, 4, 1, 5], 3);
        data.extend_from_slice(&[0, 0, 2, 0xFF, 0x80]);
        assert_eq!(decode_all(&data, 3, 5).unwrap(), [3, 1, 4, 1, 5]);
        let mut dec = HybridDecoder::new(&data, 3).unwrap();
        dec.skip(8).unwrap();
        assert_eq!(dec.next_run(1).unwrap(), None);
        assert_eq!(dec.peek_rle().unwrap(), None);
    }

    #[test]
    fn truncated_and_flipped_streams() {
        let mut rng = StdRng::seed_from_u64(5);
        for bit_width in [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32] {
            let n = or_miri(300, 150);
            let values = gen_values(&mut rng, n, bit_width);
            let data = encoded(&values, bit_width);

            for len in lengths(0..data.len()) {
                let short = &data[..len];
                let mut dec = HybridDecoder::new(short, bit_width).unwrap();
                let mut out = Vec::new();
                match dec.decode(n, &mut out) {
                    Ok(()) => assert_eq!(out, values),
                    Err(_) => assert!(out.is_empty()),
                }

                let _ = HybridDecoder::new(short, bit_width).unwrap().skip(n);
                let _ = by_runs_checked(short, bit_width);
            }

            for _ in 0..or_miri(300, 10) {
                let mut bad = data.clone();
                for _ in 0..rng.random_range(1..4) {
                    if bad.is_empty() {
                        break;
                    }
                    let i = rng.random_range(0..bad.len());
                    bad[i] ^= 1 << rng.random_range(0..8);
                }

                let mut dec = HybridDecoder::new(&bad, bit_width).unwrap();
                let _ = dec.decode_checked(n, 17, &mut Vec::new());
                let _ = HybridDecoder::new(&bad, bit_width).unwrap().skip(n * 2);
                if bit_width <= 8 {
                    let _ = HybridDecoder::new(&bad, bit_width)
                        .unwrap()
                        .decode_u8(n, &mut Vec::new());
                }
                if bit_width == 1 {
                    let _ = HybridDecoder::new(&bad, 1)
                        .unwrap()
                        .decode_bits(n, &mut BitBuilder::new(0));
                }
                let _ = by_runs_checked(&bad, bit_width);
            }
        }
    }

    /// [`by_runs`] that stops at the first error, and checks the run invariants.
    fn by_runs_checked(data: &[u8], bit_width: u8) -> usize {
        let mut dec = HybridDecoder::new(data, bit_width).unwrap();
        let mut total = 0;
        while let Ok(Some(run)) = dec.next_run(1000) {
            if let Run::BitPacked { data, offset, len } = run {
                assert!(offset < 8);
                assert_eq!(
                    Some(data.len()),
                    crate::bitpack::packed_len(offset + len, bit_width)
                );
            }
            total += run.len();
        }
        total
    }

    /// A ULEB128 varint padded with `extra` redundant bytes, as a writer that
    /// reserves room for a header may leave it.
    fn padded_varint(v: u64, extra: usize, out: &mut Vec<u8>) {
        let mut bytes = Vec::new();
        varint(v, &mut bytes);
        let last = bytes.len() - 1;
        bytes[last] |= 0x80;
        bytes.extend(std::iter::repeat_n(0x80, extra));
        let last = bytes.len() - 1;
        bytes[last] &= 0x7F;
        if bytes.len() <= 10 {
            out.extend_from_slice(&bytes);
        } else {
            varint(v, out);
        }
    }

    /// A stream of `n` values as writers other than ours produce them: RLE runs
    /// of any length, bit-packed runs of 0 groups, headers of redundant bytes, and
    /// a last bit-packed group cut after the bytes of the last value. Returns the
    /// stream and its values, the padding of bit-packed runs included.
    pub(crate) fn foreign_stream<R: Rng>(
        rng: &mut R,
        n: usize,
        bit_width: u8,
        max: u32,
    ) -> (Vec<u8>, Vec<u32>) {
        let max = max.min(max_value(bit_width));
        let (mut data, mut values) = (Vec::new(), Vec::new());
        let header = |rng: &mut R, v: u64, data: &mut Vec<u8>| match rng.random_range(0..4) {
            0 => padded_varint(v, rng.random_range(1..4), data),
            _ => varint(v, data),
        };
        while values.len() < n {
            let left = n - values.len();
            match rng.random_range(0..10) {
                0 => header(rng, 1, &mut data),
                1..=4 => {
                    let len = match rng.random_range(0..3) {
                        0 => rng.random_range(1..8),
                        1 => rng.random_range(8..300),
                        _ => rng.random_range(1..20_000),
                    }
                    .min(left);
                    let v = rng.random_range(0..=max);
                    header(rng, (len as u64) << 1, &mut data);
                    data.extend_from_slice(&v.to_le_bytes()[..bit_width.div_ceil(8) as usize]);
                    values.extend(std::iter::repeat_n(v, len));
                }
                _ => {
                    let groups = rng.random_range(1..=(left.div_ceil(8)).min(70));
                    let v: Vec<u32> = (0..groups * 8)
                        .map(|_| match rng.random_range(0..4) {
                            0 => max,
                            _ => rng.random_range(0..=max),
                        })
                        .collect();
                    header(rng, ((groups as u64) << 1) | 1, &mut data);
                    let mut run = Vec::new();
                    packed(&mut run, &v, bit_width);
                    let skip = run.iter().position(|&b| b & 0x80 == 0).unwrap() + 1;
                    let start = data.len();
                    data.extend_from_slice(&run[skip..]);
                    let take = groups * 8 >= left;
                    if take && rng.random_bool(0.5) {
                        // Cut after the last value's bytes: the stream ends here
                        data.truncate(start + (left * bit_width as usize).div_ceil(8));
                        values.extend_from_slice(&v[..left]);
                        return (data, values);
                    }
                    values.extend(v);
                }
            }
        }
        (data, values)
    }

    /// A stream of 1-bit values with every case of the run logic that
    /// [`HybridDecoder::for_each_bit_run`] repeats from
    /// [`HybridDecoder::load_run`]: RLE runs of any length (up to the
    /// largest) behind headers of redundant bytes, empty, cut and truncated
    /// bit-packed runs, RLE values above 1 and cut before their byte, a
    /// header of 0 with bytes after it, and headers that do not end or
    /// overflow; then a few bits flipped, at times.
    pub(crate) fn hostile_bit_stream<R: Rng>(rng: &mut R) -> Vec<u8> {
        let mut data = Vec::new();
        let header = |rng: &mut R, v: u64, data: &mut Vec<u8>| match rng.random_range(0..4) {
            0 => padded_varint(v, rng.random_range(1..9), data),
            _ => varint(v, data),
        };
        for _ in 0..rng.random_range(0..40) {
            match rng.random_range(0..40) {
                0..=11 => {
                    let len: u64 = match rng.random_range(0..10) {
                        0..=3 => rng.random_range(1..8),
                        4..=7 => rng.random_range(8..300),
                        8 => rng.random_range(300..5000),
                        _ => (1 << 31) - 1,
                    };
                    header(rng, len << 1, &mut data);
                    data.push(u8::from(rng.random_bool(0.5)));
                }
                12..=25 => {
                    let groups = rng.random_range(1..40);
                    header(rng, (groups << 1) | 1, &mut data);
                    data.extend((0..groups).map(|_| rng.random::<u8>()));
                }
                26..=29 => header(rng, 1, &mut data),
                30 => {
                    // Cut: fewer bytes than the run declares, then the end
                    let groups = rng.random_range(2..40);
                    header(rng, (groups << 1) | 1, &mut data);
                    data.extend((0..rng.random_range(0..groups)).map(|_| rng.random::<u8>()));
                    break;
                }
                31 => {
                    let len: u64 = rng.random_range(1..50);
                    header(rng, len << 1, &mut data);
                    data.push(rng.random_range(2..=255));
                }
                32 => {
                    let len: u64 = rng.random_range(1..50);
                    header(rng, len << 1, &mut data);
                    break;
                }
                33 | 34 => {
                    header(rng, 0, &mut data);
                    data.extend((0..rng.random_range(0..9)).map(|_| rng.random::<u8>()));
                    break;
                }
                35 => {
                    data.extend(std::iter::repeat_n(0x80, rng.random_range(1..12)));
                    break;
                }
                36 => {
                    varint(rng.random_range(1u64 << 32..1 << 40), &mut data);
                    data.push(1);
                }
                _ => {
                    // The largest bit-packed run, with the bytes of a few groups
                    header(rng, (u64::from(u32::MAX >> 1) << 1) | 1, &mut data);
                    data.extend((0..rng.random_range(0..20)).map(|_| rng.random::<u8>()));
                    break;
                }
            }
        }
        if !data.is_empty() && rng.random_bool(0.2) {
            for _ in 0..rng.random_range(1..4) {
                let at = rng.random_range(0..data.len());
                data[at] ^= 1 << rng.random_range(0..8);
            }
        }
        data
    }

    /// A [`BitRuns`] that records the values it is handed.
    struct Recorded(Vec<bool>);

    impl BitRuns for Recorded {
        fn fill(&mut self, value: bool, len: usize) {
            self.0.extend(std::iter::repeat_n(value, len));
        }

        fn bits(&mut self, data: &[u8], offset: usize, len: usize) {
            self.0
                .extend((offset..offset + len).map(|i| (data[i / 8] >> (i % 8)) & 1 == 1));
        }
    }

    /// [`HybridDecoder::for_each_bit_run`] against the run path of every
    /// other method over the same hostile streams, each decoder in turn
    /// leaving runs half-consumed for the other methods to continue.
    #[test]
    fn bit_runs_agree_with_load_run() {
        let mut rng = StdRng::seed_from_u64(10);
        for _ in 0..or_miri(1500, 30) {
            let data = hostile_bit_stream(&mut rng);
            let mut a = HybridDecoder::new(&data, 1).unwrap();
            let mut b = a.clone();
            for _ in 0..30 {
                let k = match rng.random_range(0..4) {
                    0 => rng.random_range(1..10),
                    1 => rng.random_range(1..100),
                    2 => rng.random_range(1..1000),
                    _ => rng.random_range(1..10_000),
                };
                // `a` decodes bits through `for_each_bit_run`, `b` through
                // the run path; both take the other steps the same way
                let (ra, rb) = match rng.random_range(0..6) {
                    0 | 1 => {
                        let mut got = Recorded(Vec::new());
                        let ra = a.for_each_bit_run(k, &mut got).map(|()| got.0);
                        let mut want = Vec::new();
                        let rb = b
                            .decode(k, &mut want)
                            .map(|()| want.iter().map(|&v| v == 1).collect());
                        (ra, rb)
                    }
                    2 => {
                        let mut got = Recorded(Vec::new());
                        let ra = a.for_each_bit_run(k, &mut got).map(|()| got.0);
                        let mut want = BitBuilder::new(0);
                        let rb = b.decode_bits(k, &mut want).map(|_| want.iter().collect());
                        (ra, rb)
                    }
                    3 => {
                        let (mut x, mut y) = (Vec::new(), Vec::new());
                        let ra = a
                            .decode(k, &mut x)
                            .map(|()| x.iter().map(|&v| v == 1).collect());
                        let rb = b
                            .decode(k, &mut y)
                            .map(|()| y.iter().map(|&v| v == 1).collect());
                        (ra, rb)
                    }
                    4 => (a.skip(k).map(|()| vec![]), b.skip(k).map(|()| vec![])),
                    _ => {
                        let peek = |d: &mut HybridDecoder<'_>| {
                            d.peek_rle().map(|r| match r {
                                Some((v, len)) => vec![v == 1; len.min(64)],
                                None => vec![],
                            })
                        };
                        (peek(&mut a), peek(&mut b))
                    }
                };
                match (ra, rb) {
                    (Ok(x), Ok(y)) => assert_eq!(x, y, "{data:?}"),
                    (Err(_), Err(_)) => break,
                    (x, y) => panic!("{x:?} against {y:?} on {data:?}"),
                }
            }
        }
    }

    #[test]
    fn foreign_streams_against_reference() {
        let mut rng = StdRng::seed_from_u64(6);
        for _ in 0..or_miri(300, 8) {
            let bit_width = rng.random_range(0..=32u8);
            let n = rng.random_range(0..or_miri(3000, 1000));
            let (data, values) = foreign_stream(&mut rng, n, bit_width, u32::MAX);
            let mut dec = HybridDecoder::new(&data, bit_width).unwrap();
            let mut pos = 0;
            while pos < n {
                let k = rng.random_range(1..400).min(n - pos);
                let want = &values[pos..pos + k];
                let mut out = vec![1];
                match rng.random_range(0..7) {
                    0 => {
                        let mut got = Vec::new();
                        while got.len() < k {
                            match dec.next_run(k - got.len()).unwrap().unwrap() {
                                Run::Rle { value, len } => {
                                    got.extend(std::iter::repeat_n(value, len));
                                }
                                Run::BitPacked { data, offset, len } => {
                                    assert!(bit_width > 0);
                                    crate::bitpack::unpack(
                                        bit_width,
                                        data.data(),
                                        offset,
                                        len,
                                        &mut got,
                                    )
                                    .unwrap();
                                }
                            }
                        }
                        assert_eq!(got, want);
                    }
                    1 => {
                        if let Some((v, left)) = dec.peek_rle().unwrap() {
                            let m = left.min(n - pos);
                            assert!(values[pos..pos + m].iter().all(|&x| x == v));
                        }
                        continue;
                    }
                    2 => dec.skip(k).unwrap(),
                    3 => {
                        dec.decode(k, &mut out).unwrap();
                        assert_eq!(out[1..], *want);
                    }
                    4 => {
                        let m = dec.decode_max(k, &mut out).unwrap();
                        assert_eq!(m, want.iter().copied().max().unwrap());
                        assert_eq!(out[1..], *want);
                    }
                    5 if bit_width <= 8 => {
                        let mut out = vec![1u8];
                        dec.decode_u8(k, &mut out).unwrap();
                        assert!(out[1..].iter().zip(want).all(|(&a, &b)| u32::from(a) == b));
                    }
                    6 if bit_width == 1 => {
                        let mut out = BitBuilder::new(0);
                        out.append(true);
                        let ones = dec.decode_bits(k, &mut out).unwrap();
                        assert_eq!(ones, want.iter().filter(|&&v| v == 1).count());
                        let bits = out;
                        assert!(bits.iter().skip(1).eq(want.iter().map(|&v| v == 1)));
                    }
                    _ => dec.skip(k).unwrap(),
                }
                pos += k;
            }
        }
    }

    #[test]
    fn width_zero_and_empty_requests() {
        // A bit-packed run of bit width 0 is an RLE run of zeros
        let mut dec = HybridDecoder::new(&[(4 << 1) | 1], 0).unwrap();
        assert_eq!(
            dec.next_run(100).unwrap(),
            Some(Run::Rle { value: 0, len: 32 })
        );
        assert_eq!(dec.next_run(1).unwrap(), None);
        assert!(dec.next_run(0).is_err());

        let dec = HybridDecoder::dictionary_indices(&[]).unwrap();
        assert_eq!(dec.bit_width(), 0);
        assert!(dec.clone().skip(1).is_err());
        let mut dec = HybridDecoder::dictionary_indices(&[3, 2, 5]).unwrap();
        assert_eq!(dec.bit_width(), 3);
        assert_eq!(
            dec.next_run(9).unwrap(),
            Some(Run::Rle { value: 5, len: 1 })
        );
        assert!(HybridDecoder::dictionary_indices(&[33, 2, 5]).is_err());
    }

    /// On every error the outputs remain unchanged, and no count panics.
    #[test]
    fn errors_leave_outputs_unchanged() {
        let data = encoded(&[1, 2, 3, 4, 5, 6, 7, 0, 7, 7, 7], 3);
        let ok = HybridDecoder::new(&data, 3).unwrap();
        for n in [17, 100, usize::MAX / 8, usize::MAX] {
            let mut out = vec![9u32, 8];
            assert!(ok.clone().decode(n, &mut out).is_err());
            assert!(ok.clone().decode_max(n, &mut out).is_err());
            assert!(ok.clone().decode_checked(n, 8, &mut out).is_err());
            assert_eq!(out, [9, 8]);
            let mut bytes = vec![3u8];
            // 2^61 bytes
            if crate::buffers::HUGE_RESERVATIONS_FAIL || n != usize::MAX / 8 {
                assert!(ok.clone().decode_u8(n, &mut bytes).is_err());
            }
            assert_eq!(bytes, [3]);
            assert!(ok.clone().skip(n).is_err());
        }
        let mut out = vec![9u32];
        assert!(ok.clone().decode_checked(11, 7, &mut out).is_err());
        assert_eq!(out, [9]);

        // Too wide for `u8`, or not 1 bit wide for bits
        let wide = HybridDecoder::new(&data, 9).unwrap();
        let mut bytes = vec![3u8];
        assert!(wide.clone().decode_u8(1, &mut bytes).is_err());
        assert_eq!(bytes, [3]);

        let bits = encoded(&[1, 0, 1, 1, 0, 0, 0, 1, 1], 1);
        for n in [17, 1000, usize::MAX / 2, usize::MAX] {
            let mut out = BitBuilder::new(0);
            out.append_slice(&[true, false, true]);
            // Bits in 2^60 bytes
            if crate::buffers::HUGE_RESERVATIONS_FAIL || n != usize::MAX / 2 {
                assert!(
                    HybridDecoder::new(&bits, 1)
                        .unwrap()
                        .decode_bits(n, &mut out)
                        .is_err()
                );
            }
            assert!(wide.clone().decode_bits(1, &mut out).is_err());
            assert_eq!(out.len(), 3);
            assert_eq!(out.as_slice(), [0b101]);
        }

        // A width-0 run of 2^34 values, asked for at once
        let mut data = Vec::new();
        varint(u64::from(u32::MAX), &mut data);
        let mut out = vec![1u32];
        let r = HybridDecoder::new(&data, 0)
            .unwrap()
            .decode(usize::MAX / 2, &mut out);
        assert!(r.is_err());
        assert_eq!(out, [1]);
        let mut out = Vec::new();
        assert!(crate::bitpack::unpack(0, &[], 0, usize::MAX, &mut out).is_err());
        assert!(crate::bitpack::unpack(0, &[], 1, usize::MAX, &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn peek_rle_consumes_nothing() {
        let mut data = Vec::new();
        varint(1, &mut data);
        rle(&mut data, 10, 5, 3);
        packed(&mut data, &[1, 2, 3, 4, 5, 6, 7, 0], 3);
        let mut dec = HybridDecoder::new(&data, 3).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), Some((5, 10)));
        dec.skip(4).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), Some((5, 6)));
        dec.skip(6).unwrap();
        assert_eq!(dec.peek_rle().unwrap(), None);
        let mut out = Vec::new();
        dec.decode(8, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(dec.peek_rle().unwrap(), None);
    }

    #[test]
    fn hybrid_state_bind_commit_matches_decoder() {
        let mut rng = StdRng::seed_from_u64(99);
        for bit_width in [0u8, 1, 3, 7, 13, 24] {
            let n = or_miri(513, 65);
            let values = gen_values(&mut rng, n, bit_width);
            let stream = encoded(&values, bit_width);
            let mut framed = vec![0xAA, 0xBB, 0xCC];
            let start = framed.len();
            framed.extend_from_slice(&stream);
            let end = framed.len();
            framed.extend_from_slice(&[0xDD, 0xEE]);

            let mut state = HybridState::new(&framed, start..end, bit_width).unwrap();
            let mut got = Vec::new();
            let mut pos = 0;
            while pos < n {
                let step = rng.random_range(1..=19).min(n - pos);
                if rng.random_bool(0.25) {
                    state.with_decoder(&framed, |d| d.skip(step)).unwrap();
                    got.extend_from_slice(&values[pos..pos + step]);
                } else {
                    state
                        .with_decoder(&framed, |d| d.decode(step, &mut got))
                        .unwrap();
                }
                pos += step;
            }
            assert_eq!(got, values, "bit_width={bit_width}");
        }
        let mut empty = HybridState::dictionary_indices(&[]).unwrap();
        let mut out = Vec::new();
        assert!(empty.with_decoder(&[], |d| d.decode(1, &mut out)).is_err());
    }
}
