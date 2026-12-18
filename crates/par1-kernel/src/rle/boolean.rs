//! `RLE` encoding of `BOOLEAN` values: a 4-byte little-endian length, then
//! the values RLE / bit-packing hybrid encoded with bit width 1, as in data
//! pages of both versions. [`RleBoolEncoder`] writes it, [`RleBoolDecoder`]
//! reads it.
//!
//! Groups of 8 values start at the start of the
//! page and after each RLE run. A group of 8 equal values starts an RLE run,
//! which extends over every following copy of the value; other groups are
//! bit-packed, at most 63 per run. At the end, fewer than 8 values join the
//! open bit-packed run, padded, or else become an RLE run if they are equal.

use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBuilder;

use par1_format::errors::Result;
use par1_format::thrift::{encode_varint, varint_len};

use crate::bitpack::low_bits;
use crate::rle::{BoundHybrid, HybridDecoder, HybridState, MAX_RUN, split_length_prefixed};

/// Maximum number of 8-value groups in a single bit-packed run.
const MAX_GROUPS: usize = 63;

/// Encoder of pages of `RLE` booleans, fed with bits LSB-first as in Arrow
/// bitmaps.
///
/// For each page: [`Self::begin`], any number of [`Self::push_bitmap`],
/// [`Self::push_bits`] and [`Self::push_constant`], [`Self::finish`]. Runs
/// are written to `out` as soon as they close; at most 7 values and the
/// length of the open RLE run are kept in the encoder.
#[derive(Debug, Clone, Default)]
pub struct RleBoolEncoder {
    /// Position of the length prefix in `out`.
    start: usize,
    /// Pending values: fewer than 8, and none during an RLE run.
    acc: u64,
    acc_len: u32,
    /// The open RLE run, if `rle_len > 0`.
    rle_len: usize,
    rle_value: bool,
    /// The open bit-packed run, if `groups > 0`: its header's position in
    /// `out`, and its number of groups.
    packed_at: usize,
    groups: usize,
    values: usize,
}

impl RleBoolEncoder {
    /// Creates an empty boolean RLE encoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Upper bound of the bytes of a page of `num_values` values: every run
    /// but the last costs at most 2 bytes per 8 values it covers.
    pub fn max_encoded_len(num_values: usize) -> usize {
        num_values.div_ceil(8).saturating_mul(2).saturating_add(6)
    }

    /// Starts a page at the end of `out`, dropping any unfinished page.
    pub fn begin(&mut self, out: &mut Vec<u8>) {
        *self = Self {
            start: out.len(),
            ..Self::default()
        };
        out.extend_from_slice(&[0; 4]);
    }

    /// Number of values pushed to the page so far.
    pub fn len(&self) -> usize {
        self.values
    }

    /// Whether no values have been pushed to the page yet.
    pub fn is_empty(&self) -> bool {
        self.values == 0
    }

    /// Upper bound of the bytes [`Self::finish`] would leave in the page if
    /// no more values came, given the length of `out`. It exceeds the
    /// actual size by at most 1 byte.
    pub fn estimated_len(&self, out_len: usize) -> usize {
        let rle = if self.rle_len > 0 {
            let full = self.rle_len / MAX_RUN;
            let rem = self.rle_len % MAX_RUN;
            full * (varint_len((MAX_RUN as u64) << 1) + 1)
                + usize::from(rem > 0) * (varint_len((rem as u64) << 1) + 1)
        } else {
            0
        };

        // A pending partial group costs a byte in the open bit-packed run,
        // or 2 bytes as a run of its own
        let partial = if self.acc_len > 0 { 2 } else { 0 };
        out_len - self.start + rle + partial
    }

    /// Appends the `len` bits of `bitmap` from bit `offset`.
    pub fn push_bitmap(&mut self, out: &mut Vec<u8>, bitmap: &[u8], offset: usize, len: usize) {
        let chunks = BitChunks::new(bitmap, offset, len);

        for word in &chunks {
            self.push_bits(out, word, 64);
        }

        let rest = chunks.remainder_len() as u32;

        if rest > 0 {
            self.push_bits(out, chunks.remainder_bits(), rest);
        }
    }

    /// Appends `len` copies of `value`.
    pub fn push_constant(&mut self, out: &mut Vec<u8>, value: bool, mut len: usize) {
        let word = if value { u64::MAX } else { 0 };

        while len > 0 {
            if self.rle_len > 0 && self.rle_value == value {
                self.rle_len += len;
                self.values += len;
                return;
            }

            let n = len.min(64);
            self.push_bits(out, word & low_bits(n as u32), n as u32);
            len -= n;
        }
    }

    /// Appends the low `n` (at most 64) bits of `bits`.
    #[inline]
    pub fn push_bits(&mut self, out: &mut Vec<u8>, bits: u64, n: u32) {
        debug_assert!(n <= 64);
        let n = n.min(64);
        self.values += n as usize;
        let mut bits = u128::from(self.acc) | (u128::from(bits & low_bits(n)) << self.acc_len);
        let mut len = self.acc_len + n;
        loop {
            if self.rle_len > 0 {
                let same = if self.rle_value {
                    (!bits).trailing_zeros()
                } else {
                    bits.trailing_zeros()
                }
                .min(len);

                self.rle_len += same as usize;
                bits >>= same;
                len -= same;

                if len == 0 {
                    break;
                }

                self.close_rle(out);
            }

            if len >= 64 && self.groups + 8 <= MAX_GROUPS && !has_uniform_byte(bits as u64) {
                // Eight bit-packed groups at once
                self.open_packed(out);
                out.extend_from_slice(&(bits as u64).to_le_bytes());
                self.groups += 8;

                if self.groups == MAX_GROUPS {
                    self.close_packed(out);
                }

                bits >>= 64;
                len -= 64;
                continue;
            }

            if len < 8 {
                break;
            }

            let group = bits as u8;
            bits >>= 8;
            len -= 8;

            if group == 0 || group == u8::MAX {
                self.close_packed(out);
                self.rle_value = group != 0;
                self.rle_len = 8;
            } else {
                self.open_packed(out);
                out.push(group);
                self.groups += 1;

                if self.groups == MAX_GROUPS {
                    self.close_packed(out);
                }
            }
        }

        self.acc = bits as u64;
        self.acc_len = len;
    }

    /// Writes the rest of the page and its length prefix.
    pub fn finish(&mut self, out: &mut Vec<u8>) {
        if self.rle_len > 0 {
            debug_assert_eq!(self.acc_len, 0);
            self.close_rle(out);
        } else if self.acc_len > 0 {
            let (bits, len) = (self.acc, self.acc_len);

            if self.groups == 0 && (bits == 0 || bits == low_bits(len)) {
                self.rle_value = bits != 0;
                self.rle_len = len as usize;
                self.close_rle(out);
            } else {
                self.open_packed(out);
                out.push(bits as u8);
                self.groups += 1;
            }
        }

        self.close_packed(out);
        let len = (out.len() - self.start - 4) as u32;
        out[self.start..self.start + 4].copy_from_slice(&len.to_le_bytes());
        *self = Self::default();
    }

    #[inline]
    fn open_packed(&mut self, out: &mut Vec<u8>) {
        if self.groups == 0 {
            self.packed_at = out.len();
            out.push(0);
        }
    }

    #[inline]
    fn close_packed(&mut self, out: &mut [u8]) {
        if self.groups > 0 {
            out[self.packed_at] = ((self.groups << 1) | 1) as u8;
            self.groups = 0;
        }
    }

    fn close_rle(&mut self, out: &mut Vec<u8>) {
        let value = u8::from(self.rle_value);
        let mut remaining = self.rle_len;
        while remaining > 0 {
            let run = remaining.min(MAX_RUN);
            encode_varint(out, (run as u64) << 1);
            out.push(value);
            remaining -= run;
        }
        self.rle_len = 0;
    }
}

/// Live decoder borrowing an [`RleBoolState`]'s cursor directly alongside its
/// backing slice.
#[derive(Debug)]
pub struct BoundRleBool<'a> {
    decoder: BoundHybrid<'a>,
}

impl<'a> BoundRleBool<'a> {
    /// Clones the current stream view and cursor into an independent owned
    /// [`RleBoolDecoder`] for read-only lookahead.
    #[inline(always)]
    pub fn fork(&self) -> RleBoolDecoder<'a> {
        RleBoolDecoder {
            decoder: self.decoder.fork(),
        }
    }

    /// Appends the next `n` values to `out` and returns how many are true; fails
    /// if the page holds fewer values.
    #[inline(always)]
    pub fn decode(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.decoder.decode_bits(n, out)
    }

    /// Skips the next `n` values.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.decoder.skip(n)
    }
}

/// Decoder of the `RLE` encoded `BOOLEAN` values of a data page, under the
/// [decoding contract](crate#decoding-contract).
#[derive(Debug, Clone)]
pub struct RleBoolDecoder<'a> {
    decoder: HybridDecoder<'a>,
}

impl<'a> RleBoolDecoder<'a> {
    /// A decoder of the values section `data` of a page, which starts with the
    /// 4-byte little-endian length of the encoded values. Bytes after them are
    /// ignored.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let (values, _) = split_length_prefixed(data, "RLE booleans")?;
        Ok(Self {
            decoder: HybridDecoder::new(values, 1)?,
        })
    }

    /// Borrows this decoder as a [`BoundRleBool`].
    #[inline(always)]
    pub fn as_bound(&mut self) -> BoundRleBool<'_> {
        BoundRleBool {
            decoder: self.decoder.as_bound(),
        }
    }

    /// Appends the next `n` values to `out` and returns how many are true; fails
    /// if the page holds fewer values.
    #[inline(always)]
    pub fn decode(&mut self, n: usize, out: &mut BitBuilder) -> Result<usize> {
        self.as_bound().decode(n, out)
    }

    /// Skips the next `n` values.
    #[inline(always)]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.as_bound().skip(n)
    }
}

/// Lifetime-free cursor state for [`RleBoolDecoder`].
#[derive(Debug, Clone)]
pub struct RleBoolState {
    decoder: HybridState,
}

impl RleBoolState {
    /// Creates a state for the length-prefixed `RLE` boolean values at the
    /// start of `data`.
    pub fn new(data: &[u8]) -> Result<Self> {
        let (values, _) = split_length_prefixed(data, "RLE booleans")?;
        Ok(Self {
            decoder: HybridState::new(data, 4..4 + values.len(), 1)?,
        })
    }

    /// Creates an empty boolean `RLE` state safe to bind against any slice
    /// (including an empty all-nulls value section).
    pub fn empty() -> Self {
        Self {
            decoder: HybridState::empty(1).expect("bit width 1 is valid"),
        }
    }

    /// Binds this state to `data`, returning a live [`BoundRleBool`].
    #[inline(always)]
    pub fn bind<'a>(&'a mut self, data: &'a [u8]) -> BoundRleBool<'a> {
        BoundRleBool {
            decoder: self.decoder.bind(data),
        }
    }
}

/// Whether a byte of `x` is 0x00 or 0xFF.
#[inline(always)]
fn has_uniform_byte(x: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let zero = |v: u64| v.wrapping_sub(LO) & !v & HI != 0;
    zero(x) || zero(!x)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    fn encode_page(bits: &[bool]) -> Vec<u8> {
        let mut enc = RleBoolEncoder::new();
        let mut out = vec![0xAB];
        enc.begin(&mut out);
        let mut i = 0;
        while i < bits.len() {
            // Constant stretches, bitmaps and single values
            let k = (bits.len() - i).min(1 + i % 97);
            let chunk = &bits[i..i + k];

            if chunk.iter().all(|&b| b == chunk[0]) {
                enc.push_constant(&mut out, chunk[0], k);
            } else {
                let bitmap: Vec<u8> = chunk
                    .chunks(8)
                    .map(|c| {
                        c.iter()
                            .enumerate()
                            .fold(0, |a, (j, &b)| a | (u8::from(b) << j))
                    })
                    .collect();
                enc.push_bitmap(&mut out, &bitmap, 0, k);
            }

            i += k;
        }

        enc.finish(&mut out);
        out.remove(0);
        out
    }

    #[test]
    fn round_trip() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..or_miri(400, 6) {
            let n = rng.random_range(0..or_miri(3000, 1500));
            let density = [0.0, 0.01, 0.5, 0.99, 1.0][rng.random_range(0..5)];
            let run = rng.random_range(1..100);
            let mut bits = Vec::with_capacity(n);
            while bits.len() < n {
                let b = rng.random_bool(density);
                let k = rng.random_range(1..=run).min(n - bits.len());
                bits.extend(std::iter::repeat_n(b, k));
            }

            let mut page = encode_page(&bits);
            page.extend_from_slice(&[0xFF; 3]);
            let mut dec = RleBoolDecoder::new(&page).unwrap();
            let mut out = BitBuilder::new(0);
            let lead = rng.random_range(0..10);
            out.append_n(lead, false);
            let mut pos = 0;
            while pos < n {
                let k = rng.random_range(1..300).min(n - pos);

                if rng.random_bool(0.2) {
                    dec.skip(k).unwrap();
                    out.append_slice(&bits[pos..pos + k]);
                } else {
                    let ones = dec.decode(k, &mut out).unwrap();
                    assert_eq!(ones, bits[pos..pos + k].iter().filter(|&&b| b).count());
                }

                pos += k;
            }

            let got = out;
            assert!(got.iter().skip(lead).eq(bits.iter().copied()));

            // At most the padding of the last group remains
            assert!(dec.decode(8, &mut BitBuilder::new(0)).is_err());
        }
    }

    #[test]
    fn malformed_pages() {
        let mut rng = StdRng::seed_from_u64(2);
        assert!(RleBoolDecoder::new(&[]).is_err());
        assert!(RleBoolDecoder::new(&[1, 0, 0]).is_err());
        assert!(RleBoolDecoder::new(&[2, 0, 0, 0, 2]).is_err());
        assert!(RleBoolDecoder::new(&[0xFF, 0xFF, 0xFF, 0xFF, 2]).is_err());
        assert!(
            RleBoolDecoder::new(&[0, 0, 0, 0])
                .unwrap()
                .decode(1, &mut BitBuilder::new(0))
                .is_err()
        );

        // An RLE value other than 0 and 1
        let mut dec = RleBoolDecoder::new(&[2, 0, 0, 0, 2, 2]).unwrap();
        assert!(dec.decode(1, &mut BitBuilder::new(0)).is_err());

        let bits: Vec<bool> = (0..500)
            .map(|i| i % 3 == 0 || (100..300).contains(&i))
            .collect();
        let page = encode_page(&bits);
        for len in 0..page.len() {
            if let Ok(mut dec) = RleBoolDecoder::new(&page[..len]) {
                let _ = dec.decode(500, &mut BitBuilder::new(0));
            }

            let mut bad = page.clone();
            bad[len] ^= 1 << rng.random_range(0..8);
            if let Ok(mut dec) = RleBoolDecoder::new(&bad) {
                let _ = dec.clone().skip(500);
                let _ = dec.decode(500, &mut BitBuilder::new(0));
            }
        }
    }

    #[test]
    fn errors_leave_outputs_unchanged() {
        let page = encode_page(&[true, false, true, true, false]);
        let mut out = BitBuilder::new(0);
        out.append_slice(&[false, true]);
        for n in [9, usize::MAX] {
            let mut dec = RleBoolDecoder::new(&page).unwrap();
            assert!(dec.decode(n, &mut out).is_err());
            assert_eq!(out.len(), 2);
            assert_eq!(out.as_slice(), [0b10]);
        }
    }

    #[test]
    fn uniform_bytes() {
        assert!(has_uniform_byte(0));
        assert!(has_uniform_byte(u64::MAX));
        assert!(has_uniform_byte(0x0102_0304_0506_FF08));
        assert!(has_uniform_byte(0x0102_0304_0500_0708));
        assert!(!has_uniform_byte(0x0102_0304_0506_0708));
        assert!(!has_uniform_byte(0x7F80_FE01_0102_0304));

        for b in 1..255u64 {
            assert!(!has_uniform_byte(b * 0x0101_0101_0101_0101), "{b}");
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn splits_rle_runs_at_max_run() {
        let mut enc = RleBoolEncoder::new();
        let mut out = Vec::new();
        enc.begin(&mut out);
        enc.push_constant(&mut out, true, MAX_RUN + 5);
        assert_eq!(enc.estimated_len(out.len()), 12);
        enc.finish(&mut out);
        assert_eq!(out, [8, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 1, 0x0A, 1]);
    }

    #[test]
    fn rle_bool_state_swap_fork_and_short_slice() {
        let bits1 = vec![
            true, false, true, true, false, false, true, false, true, true,
        ];
        let bits2 = vec![false; 20];
        let p1 = encode_page(&bits1);
        let p2 = encode_page(&bits2);
        let s1_slice = p1.as_slice();
        let s2_slice = p2.as_slice();

        let mut st1 = RleBoolState::new(s1_slice).unwrap();
        let mut st2 = RleBoolState::new(s2_slice).unwrap();
        {
            let mut b1 = st1.bind(s1_slice);
            let mut b2 = st2.bind(s2_slice);
            let mut peek = BitBuilder::new(0);
            b1.fork().decode(4, &mut peek).unwrap();
            assert_eq!(peek.iter().collect::<Vec<_>>(), bits1[..4]);

            std::mem::swap(&mut b1, &mut b2);
            let mut out2 = BitBuilder::new(0);
            b1.decode(5, &mut out2).unwrap();
            assert_eq!(out2.iter().collect::<Vec<_>>(), bits2[..5]);
            let mut out1 = BitBuilder::new(0);
            b2.decode(4, &mut out1).unwrap();
            assert_eq!(out1.iter().collect::<Vec<_>>(), bits1[..4]);
        }
        let mut rem1 = BitBuilder::new(0);
        st1.bind(s1_slice)
            .decode(bits1.len() - 4, &mut rem1)
            .unwrap();
        assert_eq!(rem1.iter().collect::<Vec<_>>(), bits1[4..]);
        let mut rem2 = BitBuilder::new(0);
        st2.bind(s2_slice)
            .decode(bits2.len() - 5, &mut rem2)
            .unwrap();
        assert_eq!(rem2.iter().collect::<Vec<_>>(), bits2[5..]);

        let mut short_st = RleBoolState::new(s1_slice).unwrap();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = short_st.bind(&s1_slice[..s1_slice.len() - 1]);
            }))
            .is_err()
        );
    }
}
