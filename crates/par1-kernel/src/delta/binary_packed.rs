//! `DELTA_BINARY_PACKED` encoding of `INT32` and `INT64` values.
//!
//! A page is a header (block size, miniblocks per block, value count, first
//! value) followed by blocks of the deltas between consecutive values. Each
//! block stores its smallest delta, the bit width of every miniblock's deltas
//! minus that minimum, and the bit-packed miniblocks. Deltas wrap in the
//! width of the values.

use par1_format::errors::{ParquetError, Result};
use par1_format::thrift::{varint_len, write_varint};

use crate::bitpack::pack32;
use crate::zigzag;

mod sealed {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// A physical type of `DELTA_BINARY_PACKED`: `i32` or `i64`.
pub trait DeltaInt:
    sealed::Sealed + Copy + Default + Ord + Send + Sync + std::fmt::Debug + 'static
{
    /// Values per miniblock of the default layout.
    const DEFAULT_MINIBLOCK: usize;
    /// Bit width of the type.
    const BITS: usize;
    #[doc(hidden)]
    const MAX: Self;

    #[doc(hidden)]
    fn wrapping_sub(self, other: Self) -> Self;

    #[doc(hidden)]
    fn to_i64(self) -> i64;

    /// Bits of the largest of `deltas` minus `min`, all at least `min`.
    #[doc(hidden)]
    fn width(deltas: &[Self], min: Self) -> u32;

    /// Appends `deltas` minus `min` packed in `width` bits each, padded with
    /// zeros to `miniblock` values.
    #[doc(hidden)]
    fn pack(deltas: &[Self], min: Self, width: u32, miniblock: usize, out: &mut Vec<u8>);
}

/// Bytes of the zigzag varint of the largest `bits`-bit value.
const fn max_zigzag_len(bits: usize) -> usize {
    bits.div_ceil(7)
}

/// Block size and number of miniblocks per block of `DELTA_BINARY_PACKED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaLayout {
    block_size: usize,
    miniblocks: usize,
}

impl DeltaLayout {
    /// Default layout for `T`: 4 miniblocks of 32 values for `i32`, or of 64
    /// values for `i64`.
    pub fn default_for<T: DeltaInt>() -> Self {
        Self {
            block_size: 4 * T::DEFAULT_MINIBLOCK,
            miniblocks: 4,
        }
    }

    /// A layout of `miniblocks` miniblocks per block of `block_size` values:
    /// blocks must be a multiple of 128 values, and miniblocks a multiple of 32.
    ///
    /// It accepts exactly the layouts that the writer's
    /// `DeltaBinaryPackedEncoderOptions` accept, so a layout built from valid
    /// options (`block_size`, `mini_blocks_per_block`) never fails.
    pub fn try_new(block_size: usize, miniblocks: usize) -> Result<Self> {
        let valid = block_size > 0
            && block_size.is_multiple_of(128)
            && miniblocks > 0
            && block_size.is_multiple_of(miniblocks)
            && (block_size / miniblocks).is_multiple_of(32);

        if !valid {
            return Err(ParquetError::General(format!(
                "invalid DELTA_BINARY_PACKED layout: {miniblocks} miniblocks per block of {block_size} values"
            )));
        }

        Ok(Self {
            block_size,
            miniblocks,
        })
    }

    /// Number of values per delta block.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of miniblocks per delta block.
    pub fn miniblocks(&self) -> usize {
        self.miniblocks
    }

    /// Number of values per miniblock (`block_size / miniblocks`).
    pub fn miniblock_len(&self) -> usize {
        self.block_size / self.miniblocks
    }

    fn write_header(&self, out: &mut Vec<u8>, num_values: usize, first: i64) {
        write_varint(out, self.block_size as u64);
        write_varint(out, self.miniblocks as u64);
        write_varint(out, num_values as u64);
        write_varint(out, zigzag(first));
    }

    /// Bytes of the header of a page of `num_values` values of `T`, at most.
    fn header_bound<T: DeltaInt>(&self, num_values: usize) -> usize {
        varint_len(self.block_size as u64)
            + varint_len(self.miniblocks as u64)
            + varint_len(num_values as u64)
            + max_zigzag_len(T::BITS)
    }

    /// Bytes of a block of `deltas` deltas of `T`, at most.
    fn block_bound<T: DeltaInt>(&self, deltas: usize) -> usize {
        let miniblock = self.miniblock_len();
        max_zigzag_len(T::BITS)
            + self.miniblocks
            + deltas.div_ceil(miniblock) * miniblock * T::BITS / 8
    }

    /// The most by which [`DeltaBitPackEncoder::estimated_len`] exceeds the
    /// size of the page: the bytes of a block of full-width deltas.
    pub fn estimate_margin<T: DeltaInt>(&self) -> usize {
        self.block_bound::<T>(self.block_size)
    }

    /// Upper bound of the bytes of a page of `num_values` values of `T`.
    pub fn max_encoded_len<T: DeltaInt>(&self, num_values: usize) -> usize {
        let deltas = num_values.saturating_sub(1);
        let (full, rest) = (deltas / self.block_size, deltas % self.block_size);
        let last = if rest > 0 {
            self.block_bound::<T>(rest)
        } else {
            0
        };

        full.saturating_mul(self.block_bound::<T>(self.block_size))
            .saturating_add(self.header_bound::<T>(num_values) + last)
    }
}

/// Encoder of pages of `DELTA_BINARY_PACKED` values of `T`.
///
/// For each page: [`Self::begin`] with the number of values, [`Self::put`]
/// (or [`Self::put_map`]) of runs of the values, [`Self::finish`]. The page
/// is appended to the `out` of these calls, which must be the same buffer
/// and must not change in between; completed blocks are written as soon as
/// their last value arrives, so nothing of a page is buffered but its open
/// block.
///
/// For a page whose number of values is not known up front, [`Self::begin_open`]
/// instead of [`Self::begin`], and [`Self::finish_open`] instead of
/// [`Self::finish`]: the blocks are appended to `out` as they complete, and
/// the header, which comes first in the page, is written separately at the
/// end.
#[derive(Debug, Clone)]
pub struct DeltaBitPackEncoder<T: DeltaInt> {
    layout: DeltaLayout,
    /// The deltas of the open block; `block_size` long.
    deltas: Vec<T>,
    in_block: usize,
    prev: T,
    declared: usize,
    seen: usize,
    /// Bytes of this page written so far.
    written: usize,
    /// Whether the first value was taken: written in the header, or kept in
    /// `first` for the header of an open page.
    header_written: bool,
    /// Whether the page was begun with [`Self::begin_open`].
    open: bool,
    first: i64,
}

impl<T: DeltaInt> DeltaBitPackEncoder<T> {
    /// Creates an encoder with the given block layout.
    pub fn new(layout: DeltaLayout) -> Self {
        Self {
            layout,
            deltas: vec![T::default(); layout.block_size],
            in_block: 0,
            prev: T::default(),
            declared: 0,
            seen: 0,
            written: 0,
            header_written: false,
            open: false,
            first: 0,
        }
    }

    /// Block layout used by this encoder.
    pub fn layout(&self) -> DeltaLayout {
        self.layout
    }

    /// Upper bound of the bytes of a page of `num_values` values.
    pub fn max_encoded_len(&self, num_values: usize) -> usize {
        self.layout.max_encoded_len::<T>(num_values)
    }

    /// Starts a page of `num_values` values, dropping any unfinished page.
    pub fn begin(&mut self, num_values: usize) {
        self.declared = num_values;
        self.seen = 0;
        self.in_block = 0;
        self.written = 0;
        self.header_written = false;
        self.open = false;
    }

    /// Starts a page whose number of values is known only at
    /// [`Self::finish_open`], dropping any unfinished page.
    pub fn begin_open(&mut self) {
        self.begin(0);
        self.open = true;
    }

    /// Upper bound of the bytes [`Self::finish`] would leave in the page if
    /// no more values came. It exceeds the actual size by less than
    /// [`DeltaLayout::estimate_margin`], and by at most 9 bytes at a block
    /// boundary.
    pub fn estimated_len(&self) -> usize {
        let header = if self.open {
            self.layout.header_bound::<T>(self.seen)
        } else if self.header_written {
            0
        } else {
            self.layout.header_bound::<T>(self.declared)
        };

        let open = if self.in_block > 0 {
            self.layout.block_bound::<T>(self.in_block)
        } else {
            0
        };

        self.written + header + open
    }

    /// Number of values appended to the page so far.
    pub fn len(&self) -> usize {
        self.seen
    }

    /// Whether no values have been appended to the page yet.
    pub fn is_empty(&self) -> bool {
        self.seen == 0
    }

    /// Appends `values` to the page.
    #[inline]
    pub fn put(&mut self, out: &mut Vec<u8>, values: &[T]) {
        self.put_map(out, values, |v| v)
    }

    /// Appends `map(v)` for each of `values` to the page, for values whose
    /// Arrow type is not the physical type.
    #[inline]
    pub fn put_map<S: Copy>(&mut self, out: &mut Vec<u8>, mut values: &[S], map: impl Fn(S) -> T) {
        if values.is_empty() {
            return;
        }

        if !self.header_written {
            let first = map(values[0]);

            if self.open {
                self.first = first.to_i64();
                self.header_written = true;
            } else {
                self.write_header(out, first.to_i64());
            }

            self.prev = first;
            self.seen += 1;
            values = &values[1..];
        }

        self.seen += values.len();
        let block_size = self.layout.block_size;

        while !values.is_empty() {
            let take = values.len().min(block_size - self.in_block);
            let (head, rest) = values.split_at(take);
            let dst = &mut self.deltas[self.in_block..self.in_block + take];
            dst[0] = map(head[0]).wrapping_sub(self.prev);

            for (d, (&v, &p)) in dst[1..].iter_mut().zip(head[1..].iter().zip(head)) {
                *d = map(v).wrapping_sub(map(p));
            }

            self.prev = map(head[take - 1]);
            self.in_block += take;
            values = rest;

            if self.in_block == block_size {
                self.flush_block(out);
            }
        }
    }

    /// Writes the rest of the page. Returns an error, leaving an invalid
    /// page, if the number of values differs from the one given to
    /// [`Self::begin`].
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<()> {
        if self.open {
            self.begin(0);
            return Err(ParquetError::General(
                "DELTA_BINARY_PACKED page begun open finished as closed".to_string(),
            ));
        }

        if !self.header_written {
            self.write_header(out, 0);
        }

        if self.in_block > 0 {
            self.flush_block(out);
        }

        let (declared, seen) = (self.declared, self.seen);
        self.begin(0);

        if declared != seen {
            return Err(ParquetError::General(format!(
                "DELTA_BINARY_PACKED page of {declared} values got {seen}"
            )));
        }

        Ok(())
    }

    /// Writes the rest of a page begun with [`Self::begin_open`]: its last
    /// block to `blocks`, the buffer of the earlier ones, and its header to
    /// `header`. The page is the header followed by the blocks.
    pub fn finish_open(&mut self, blocks: &mut Vec<u8>, header: &mut Vec<u8>) {
        debug_assert!(self.open);

        if self.in_block > 0 {
            self.flush_block(blocks);
        }

        let first = if self.seen > 0 { self.first } else { 0 };
        self.layout.write_header(header, self.seen, first);
        self.begin(0);
    }

    fn write_header(&mut self, out: &mut Vec<u8>, first: i64) {
        let start = out.len();
        self.layout.write_header(out, self.declared, first);
        self.written += out.len() - start;
        self.header_written = true;
    }

    #[inline(never)]
    fn flush_block(&mut self, out: &mut Vec<u8>) {
        let deltas = &self.deltas[..self.in_block];
        let min = deltas.iter().fold(T::MAX, |m, &d| m.min(d));
        let start = out.len();
        write_varint(out, zigzag(min.to_i64()));
        let widths = out.len();

        // Miniblocks past the last delta keep width 0 and have no bytes
        out.resize(widths + self.layout.miniblocks, 0);
        let miniblock = self.layout.miniblock_len();

        for (i, chunk) in deltas.chunks(miniblock).enumerate() {
            let width = T::width(chunk, min);
            out[widths + i] = width as u8;
            T::pack(chunk, min, width, miniblock, out);
        }

        self.written += out.len() - start;
        self.in_block = 0;
    }
}

/// Expands `$body` once for each `$i` in `0..32`, so that every index is a constant.
macro_rules! unroll32 {
    ($i:ident => $body:block) => {
        unroll32!(@ $i $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    (@ $i:ident $body:block; $($n:literal)*) => {
        $({
            let $i: usize = $n;
            $body
        })*
    };
}

/// Packs 32 values of `W` (> 32) bits each into the first `4 * W` bytes of `out`.
///
/// Every shift and offset is a constant, and one accumulator carries the
/// bits of the word being filled, which keeps this in registers.
#[inline(always)]
fn pack32_u64<const W: usize>(input: &[u64; 32], out: &mut [u8]) {
    let out = &mut out[..4 * W];
    let mut acc = 0u64;
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 64, bit % 64);
        acc |= input[i] << s;

        if s + W >= 64 {
            out[8 * w..8 * w + 8].copy_from_slice(&acc.to_le_bytes());
            acc = if s + W > 64 { input[i] >> (64 - s) } else { 0 };
        }
    });

    if W % 2 == 1 {
        // The last word holds the 32 bits of the last values
        out[4 * W - 4..].copy_from_slice(&(acc as u32).to_le_bytes());
    }
}

#[inline(always)]
fn pack_i32<const W: usize>(deltas: &[i32], min: i32, out: &mut [u8]) {
    pack_narrow::<i32, W>(deltas, out, |d| d.wrapping_sub(min) as u32)
}

/// For deltas minus `min` of at most 32 bits.
#[inline(always)]
fn pack_i64_narrow<const W: usize>(deltas: &[i64], min: i64, out: &mut [u8]) {
    pack_narrow::<i64, W>(deltas, out, |d| d.wrapping_sub(min) as u32)
}

/// Packs `sub(d)` of `deltas` into `out`, whose 32-value groups past the
/// deltas are already zero.
#[inline(always)]
fn pack_narrow<D: Copy, const W: usize>(deltas: &[D], out: &mut [u8], sub: impl Fn(D) -> u32) {
    let (chunks, rest) = deltas.as_chunks::<32>();
    let mut o = 0;
    for c in chunks {
        let buf: [u32; 32] = std::array::from_fn(|j| sub(c[j]));
        pack32::<W>(&buf, &mut out[o..]);
        o += 4 * W;
    }

    if !rest.is_empty() {
        let mut buf = [0u32; 32];
        for (b, &d) in buf.iter_mut().zip(rest) {
            *b = sub(d);
        }
        pack32::<W>(&buf, &mut out[o..]);
    }
}

#[inline(always)]
fn pack_wide<const W: usize>(deltas: &[i64], min: i64, out: &mut [u8]) {
    let (chunks, rest) = deltas.as_chunks::<32>();
    let mut o = 0;
    for c in chunks {
        let buf: [u64; 32] = std::array::from_fn(|j| c[j].wrapping_sub(min) as u64);
        pack32_u64::<W>(&buf, &mut out[o..]);
        o += 4 * W;
    }

    if !rest.is_empty() {
        let mut buf = [0u64; 32];
        for (b, &d) in buf.iter_mut().zip(rest) {
            *b = d.wrapping_sub(min) as u64;
        }
        pack32_u64::<W>(&buf, &mut out[o..]);
    }
}

/// Appends `miniblock * width / 8` zero bytes to `out` and returns them.
#[inline(always)]
fn miniblock_bytes(out: &mut Vec<u8>, width: u32, miniblock: usize) -> &mut [u8] {
    let at = out.len();
    out.resize(at + miniblock * width as usize / 8, 0);
    &mut out[at..]
}

macro_rules! dispatch {
    ($width:expr, $f:ident($deltas:expr, $min:expr, $out:expr); $($w:literal)*) => {
        match $width {
            0 => {}
            $($w => $f::<$w>($deltas, $min, $out),)*
            w => unreachable!("bit width {w}"),
        }
    };
}

impl DeltaInt for i32 {
    const DEFAULT_MINIBLOCK: usize = 32;
    const BITS: usize = 32;
    const MAX: Self = i32::MAX;

    #[inline(always)]
    fn wrapping_sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        self as i64
    }

    #[inline]
    fn width(deltas: &[Self], min: Self) -> u32 {
        let or = deltas
            .iter()
            .fold(0u32, |acc, &d| acc | d.wrapping_sub(min) as u32);
        32 - or.leading_zeros()
    }

    #[inline]
    fn pack(deltas: &[Self], min: Self, width: u32, miniblock: usize, out: &mut Vec<u8>) {
        let out = miniblock_bytes(out, width, miniblock);
        dispatch!(width, pack_i32(deltas, min, out);
            1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
    }
}

impl DeltaInt for i64 {
    const DEFAULT_MINIBLOCK: usize = 64;
    const BITS: usize = 64;
    const MAX: Self = i64::MAX;

    #[inline(always)]
    fn wrapping_sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }

    #[inline(always)]
    fn to_i64(self) -> i64 {
        self
    }

    #[inline]
    fn width(deltas: &[Self], min: Self) -> u32 {
        let or = deltas
            .iter()
            .fold(0u64, |acc, &d| acc | d.wrapping_sub(min) as u64);
        64 - or.leading_zeros()
    }

    #[inline]
    fn pack(deltas: &[Self], min: Self, width: u32, miniblock: usize, out: &mut Vec<u8>) {
        let out = miniblock_bytes(out, width, miniblock);

        if width <= 32 {
            dispatch!(width, pack_i64_narrow(deltas, min, out);
                1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
        } else {
            dispatch!(width, pack_wide(deltas, min, out);
                33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64);
        }
    }
}
