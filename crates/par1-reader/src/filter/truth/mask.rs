//! SQL three-valued truth bitmaps for batch filter evaluation.
//!
//! A comparison against a null value produces `UNKNOWN`. Negating `UNKNOWN`
//! keeps it `UNKNOWN`, while combining it with `TRUE` via `OR` yields `TRUE`
//! and combining it with `FALSE` via `AND` yields `FALSE`.
//!
//! [`TruthMask`] tracks which rows are `TRUE` and which have a known result.
//! [`TruthMask::into_selection`] drops both `FALSE` and `UNKNOWN` rows once
//! all enclosing boolean operators have been evaluated.

use par1_ir::bit::{BitChunkIterator, BitChunks, low_bits, read_u64_le};
use par1_ir::buffer::RawBuf;
use par1_ir::{BitBuf, BitBuilder, BitSlice};

/// Three-valued truth state for each row in a batch.
///
/// A set bit in `val` means `TRUE`. A clear bit means `FALSE` when the row is
/// known and `UNKNOWN` otherwise. Every `TRUE` row must be known, so
/// `val & !known == 0`. `known == None` means all rows are known.
#[derive(Debug, Clone)]
pub(crate) struct TruthMask {
    val: BitBuf,
    known: Option<BitBuf>,
}

impl TruthMask {
    pub(crate) const fn new(val: BitBuf, known: Option<BitBuf>) -> Self {
        Self { val, known }
    }

    pub(crate) fn constant(len: usize, value: bool) -> Self {
        let mut b = BitBuilder::new(len);
        b.append_n(len, value);
        Self {
            val: b.finish_bit_buf(),
            known: None,
        }
    }

    pub(crate) fn unknown(len: usize) -> Self {
        let mut v = BitBuilder::new(len);
        v.append_n(len, false);
        let mut k = BitBuilder::new(len);
        k.append_n(len, false);
        Self {
            val: v.finish_bit_buf(),
            known: Some(k.finish_bit_buf()),
        }
    }

    pub(crate) fn not(self) -> Self {
        let len = self.val.len();
        let val = match &self.known {
            None => map_words_1(len, self.val.mask(), |v| !v),
            Some(k) => map_words_2(len, self.val.mask(), k.mask(), |v, kw| !v & kw),
        };
        Self {
            val,
            known: self.known,
        }
    }

    pub(crate) fn and(&self, rhs: &Self) -> Self {
        let len = self.val.len();
        let val = bit_and(self.val.mask(), rhs.val.mask());
        let known = match (&self.known, &rhs.known) {
            (None, None) => None,
            // `ak | !bv | (ak & !av)` reduces by absorption to `ak | !bv`.
            (Some(ak), None) => Some(map_words_2(len, ak.mask(), rhs.val.mask(), |ak, bv| {
                ak | !bv
            })),
            (None, Some(bk)) => Some(map_words_2(len, bk.mask(), self.val.mask(), |bk, av| {
                bk | !av
            })),
            (Some(ak), Some(bk)) => Some(map_words_4(
                len,
                ak.mask(),
                self.val.mask(),
                bk.mask(),
                rhs.val.mask(),
                |ak, av, bk, bv| (ak & bk) | (ak & !av) | (bk & !bv),
            )),
        };
        Self { val, known }
    }

    pub(crate) fn or(&self, rhs: &Self) -> Self {
        let len = self.val.len();
        let val = map_words_2(len, self.val.mask(), rhs.val.mask(), |a, b| a | b);
        let known = match (&self.known, &rhs.known) {
            (None, None) => None,
            // Under invariant `val => known`, `ak | av | bv` reduces to `ak | bv`.
            (Some(ak), None) => Some(map_words_2(len, ak.mask(), rhs.val.mask(), |ak, bv| {
                ak | bv
            })),
            (None, Some(bk)) => Some(map_words_2(len, bk.mask(), self.val.mask(), |bk, av| {
                bk | av
            })),
            (Some(ak), Some(bk)) => Some(map_words_4(
                len,
                ak.mask(),
                self.val.mask(),
                bk.mask(),
                rhs.val.mask(),
                |ak, av, bk, bv| (ak & bk) | av | bv,
            )),
        };
        Self { val, known }
    }

    /// Collapses three-valued truth into a row-selection bitmap where only
    /// `TRUE` rows survive (`FALSE` and `UNKNOWN` both map to `false`).
    pub(crate) fn into_selection(self) -> BitBuf {
        self.val
    }

    /// Drops three-valued `known` tracking once outside every enclosing `NOT`,
    /// where Kleene `AND`/`OR` cannot distinguish `FALSE` from `UNKNOWN` for
    /// top-level `WHERE` survival.
    #[inline]
    pub(crate) fn drop_known(self) -> Self {
        Self {
            val: self.val,
            known: None,
        }
    }

    /// Splits this truth mask at `mid` (`mid <= self.val.len()`) without
    /// copying backing bit buffers.
    #[cfg(test)]
    pub(crate) fn split_at(&self, mid: usize) -> (Self, Self) {
        let len = self.val.len();
        debug_assert!(mid <= len);
        let head_val = self.val.slice(0, mid).expect("split fits val");
        let tail_val = self.val.slice(mid, len - mid).expect("split fits val");
        let (head_known, tail_known) = match &self.known {
            None => (None, None),
            Some(k) => (
                Some(k.slice(0, mid).expect("split fits known")),
                Some(k.slice(mid, len - mid).expect("split fits known")),
            ),
        };
        (
            Self {
                val: head_val,
                known: head_known,
            },
            Self {
                val: tail_val,
                known: tail_known,
            },
        )
    }

    /// Computes the remaining active row mask and its exact set-bit count for
    /// subsequent children of an `AND` node after folding `self` into the
    /// running accumulator, returning `None` when zero active rows remain.
    ///
    /// When `top_level_where` is `true`, only `TRUE` rows can still survive
    /// (`FALSE` and `UNKNOWN` are equivalent once outside every `NOT`).
    /// Otherwise (`!top_level_where`), only definite `FALSE` rows (`known &&
    /// !val`) are decided, keeping both `TRUE` and `UNKNOWN` rows active.
    pub(crate) fn narrow_and_active_opt(
        &self,
        prev: Option<BitSlice<'_>>,
        top_level_where: bool,
    ) -> Option<(BitBuf, usize)> {
        let len = self.val.len();
        if len == 0 {
            return None;
        }
        if !top_level_where && let Some(known) = &self.known {
            let k = known.mask();
            return match prev {
                None => map_words_counted_2(len, self.val.mask(), k, |v, kw| v | !kw),
                Some(a) => {
                    map_words_counted_3(len, a, self.val.mask(), k, |act, v, kw| act & (v | !kw))
                }
            };
        }
        match prev {
            None => {
                let remaining = self.val.count_set();
                (remaining > 0).then(|| (self.val.clone(), remaining))
            }
            Some(a) => map_words_counted_2(len, a, self.val.mask(), |act, v| act & v),
        }
    }

    /// Computes the remaining active row mask and its exact set-bit count for
    /// subsequent children of an `OR` node after folding `self` into the
    /// running accumulator, returning `None` when zero active rows remain:
    /// rows already proven `TRUE` are decided in both two-valued and
    /// three-valued contexts.
    pub(crate) fn narrow_or_active_opt(
        &self,
        prev: Option<BitSlice<'_>>,
    ) -> Option<(BitBuf, usize)> {
        let len = self.val.len();
        if len == 0 {
            return None;
        }
        match prev {
            None => {
                if self.val.known_set_count() == Some(len) {
                    return None;
                }
                map_words_counted_1(len, self.val.mask(), |v| !v)
            }
            Some(a) => map_words_counted_2(len, a, self.val.mask(), |act, v| act & !v),
        }
    }

    /// Scatters a compact `TruthMask` evaluated over only the set bits of
    /// `active` back to length `active.len()`. Inactive positions receive
    /// definite `FALSE` (`val = false, known = true`), preserving the
    /// `val & !known == 0` invariant while enclosing `AND`/`OR` combinators
    /// ignore inactive positions.
    pub(crate) fn scatter(self, active: BitSlice<'_>) -> Self {
        let full_len = active.len();
        if full_len == 0 {
            return Self::constant(0, false);
        }
        let sub_len = self.val.len();
        debug_assert_eq!(sub_len, active.valid_count());
        let byte_len = full_len.div_ceil(8);
        let full_words = full_len / 64;
        let rem = full_len % 64;

        let mut sv = BitWordStream::new(self.val.mask());
        let act_chunks = BitChunks::new(active.bytes(), active.offset(), full_len);

        match self.known {
            None => {
                let mut val_bytes = vec![0u8; byte_len];
                let dst_chunks = &mut val_bytes.as_chunks_mut::<8>().0[..full_words];
                for (dst, mut w) in dst_chunks.iter_mut().zip(act_chunks.iter()) {
                    if w == 0 {
                        continue;
                    }
                    let out_v = if w == u64::MAX {
                        sv.take_word64()
                    } else {
                        let mut v = 0u64;
                        while w != 0 {
                            let bit = w.trailing_zeros();
                            v |= sv.next_bit() << bit;
                            w &= w - 1;
                        }
                        v
                    };
                    *dst = out_v.to_le_bytes();
                }
                if rem > 0 {
                    let mut w = act_chunks.remainder_bits();
                    if w != 0 {
                        let mut v = 0u64;
                        while w != 0 {
                            let bit = w.trailing_zeros();
                            v |= sv.next_bit() << bit;
                            w &= w - 1;
                        }
                        let tail = &mut val_bytes[full_words * 8..];
                        tail.copy_from_slice(&v.to_le_bytes()[..tail.len()]);
                    }
                }
                debug_assert!(sv.is_exhausted());
                Self {
                    val: BitBuf::try_new(RawBuf::from_vec(val_bytes), 0, full_len)
                        .expect("exact scattered bitmap length"),
                    known: None,
                }
            }
            Some(sub_known_buf) => {
                let mut sk = BitWordStream::new(sub_known_buf.mask());
                let mut val_bytes = vec![0u8; byte_len];
                let mut known_bytes = vec![u8::MAX; byte_len];
                let val_chunks = &mut val_bytes.as_chunks_mut::<8>().0[..full_words];
                let known_chunks = &mut known_bytes.as_chunks_mut::<8>().0[..full_words];
                for ((dst_v, dst_k), mut w) in val_chunks
                    .iter_mut()
                    .zip(known_chunks.iter_mut())
                    .zip(act_chunks.iter())
                {
                    if w == 0 {
                        continue;
                    }
                    let (out_v, out_k) = if w == u64::MAX {
                        (sv.take_word64(), sk.take_word64())
                    } else {
                        let mut v = 0u64;
                        let mut k = u64::MAX;
                        while w != 0 {
                            let bit = w.trailing_zeros();
                            v |= sv.next_bit() << bit;
                            k ^= (1u64 ^ sk.next_bit()) << bit;
                            w &= w - 1;
                        }
                        (v, k)
                    };
                    *dst_v = out_v.to_le_bytes();
                    *dst_k = out_k.to_le_bytes();
                }
                if rem > 0 {
                    let mut w = act_chunks.remainder_bits();
                    let mut v = 0u64;
                    let mut k = low_bits(rem as u32);
                    while w != 0 {
                        let bit = w.trailing_zeros();
                        v |= sv.next_bit() << bit;
                        k ^= (1u64 ^ sk.next_bit()) << bit;
                        w &= w - 1;
                    }
                    let tail_v = &mut val_bytes[full_words * 8..];
                    tail_v.copy_from_slice(&v.to_le_bytes()[..tail_v.len()]);
                    let tail_k = &mut known_bytes[full_words * 8..];
                    tail_k.copy_from_slice(&k.to_le_bytes()[..tail_k.len()]);
                }
                debug_assert!(sv.is_exhausted());
                debug_assert!(sk.is_exhausted());
                Self {
                    val: BitBuf::try_new(RawBuf::from_vec(val_bytes), 0, full_len)
                        .expect("exact scattered val bitmap length"),
                    known: Some(
                        BitBuf::try_new(RawBuf::from_vec(known_bytes), 0, full_len)
                            .expect("exact scattered known bitmap length"),
                    ),
                }
            }
        }
    }
}

/// Word-buffered sequential bit reader over a [`BitSlice`] avoiding per-bit
/// bounds checks and byte indexing inside [`TruthMask::scatter`].
struct BitWordStream<'a> {
    chunks: BitChunkIterator<'a>,
    rem_bits: u64,
    rem_len: usize,
    buf: u64,
    avail: usize,
}

impl<'a> BitWordStream<'a> {
    #[inline]
    fn new(mask: BitSlice<'a>) -> Self {
        let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
        Self {
            chunks: chunks.iter(),
            rem_bits: chunks.remainder_bits(),
            rem_len: chunks.remainder_len(),
            buf: 0,
            avail: 0,
        }
    }

    #[inline(always)]
    fn next_bit(&mut self) -> u64 {
        if self.avail == 0 {
            if let Some(w) = self.chunks.next() {
                self.buf = w;
                self.avail = 64;
            } else {
                debug_assert!(self.rem_len > 0);
                self.buf = self.rem_bits;
                self.avail = self.rem_len;
                self.rem_len = 0;
            }
        }
        let bit = self.buf & 1;
        self.buf >>= 1;
        self.avail -= 1;
        bit
    }

    #[inline(always)]
    fn take_word64(&mut self) -> u64 {
        if self.avail == 0 {
            return self.chunks.next().expect("scatter word available");
        }
        if self.avail == 64 {
            self.avail = 0;
            return self.buf;
        }
        let lo = self.buf;
        let lo_bits = self.avail;
        let need = 64 - lo_bits;
        if let Some(next) = self.chunks.next() {
            self.buf = next >> need;
            lo | (next << lo_bits)
        } else {
            debug_assert!(self.rem_len >= need);
            let next = self.rem_bits;
            let left = self.rem_len - need;
            self.buf = if left == 0 { 0 } else { next >> need };
            self.avail = left;
            self.rem_len = 0;
            lo | (next << lo_bits)
        }
    }

    #[inline]
    fn is_exhausted(&self) -> bool {
        self.avail == 0 && self.rem_len == 0 && self.chunks.len() == 0
    }
}

pub(crate) fn bit_and(a: BitSlice<'_>, b: BitSlice<'_>) -> BitBuf {
    map_words_2(a.len(), a, b, |x, y| x & y)
}

#[inline]
fn finish_raw_bits(bytes: Vec<u8>, len: usize) -> BitBuf {
    BitBuf::try_new(RawBuf::from_vec(bytes), 0, len).expect("exact bitmap byte length")
}

#[inline]
fn write_tail(out: &mut [u8], full: usize, rem: usize, word: u64) {
    let masked = word & low_bits(rem as u32);
    let tail = &mut out[full * 8..];
    tail.copy_from_slice(&masked.to_le_bytes()[..tail.len()]);
}

#[inline]
fn map_words_1(len: usize, a: BitSlice<'_>, f: impl Fn(u64) -> u64) -> BitBuf {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    if a.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        for (d, ac) in dst.iter_mut().zip(src_a) {
            *d = f(u64::from_le_bytes(*ac)).to_le_bytes();
        }
        if rem > 0 {
            write_tail(&mut out, full, rem, f(read_u64_le(a.bytes(), full * 8)));
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for (d, aw) in dst.iter_mut().zip(ca.iter()) {
            *d = f(aw).to_le_bytes();
        }
        if rem > 0 {
            write_tail(&mut out, full, rem, f(ca.remainder_bits()));
        }
    }
    finish_raw_bits(out, len)
}

#[inline]
fn map_words_2(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    f: impl Fn(u64, u64) -> u64,
) -> BitBuf {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    if a.offset() == 0 && b.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        let src_b = &b.bytes().as_chunks::<8>().0[..full];
        for ((d, ac), bc) in dst.iter_mut().zip(src_a).zip(src_b) {
            *d = f(u64::from_le_bytes(*ac), u64::from_le_bytes(*bc)).to_le_bytes();
        }
        if rem > 0 {
            let aw = read_u64_le(a.bytes(), full * 8);
            let bw = read_u64_le(b.bytes(), full * 8);
            write_tail(&mut out, full, rem, f(aw, bw));
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let cb = BitChunks::new(b.bytes(), b.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for ((d, aw), bw) in dst.iter_mut().zip(ca.iter()).zip(cb.iter()) {
            *d = f(aw, bw).to_le_bytes();
        }
        if rem > 0 {
            write_tail(
                &mut out,
                full,
                rem,
                f(ca.remainder_bits(), cb.remainder_bits()),
            );
        }
    }
    finish_raw_bits(out, len)
}

#[inline]
fn map_words_4(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    c: BitSlice<'_>,
    d: BitSlice<'_>,
    f: impl Fn(u64, u64, u64, u64) -> u64,
) -> BitBuf {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    if a.offset() == 0 && b.offset() == 0 && c.offset() == 0 && d.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        let src_b = &b.bytes().as_chunks::<8>().0[..full];
        let src_c = &c.bytes().as_chunks::<8>().0[..full];
        let src_d = &d.bytes().as_chunks::<8>().0[..full];
        for ((((dst_w, ac), bc), cc), dc) in
            dst.iter_mut().zip(src_a).zip(src_b).zip(src_c).zip(src_d)
        {
            let w = f(
                u64::from_le_bytes(*ac),
                u64::from_le_bytes(*bc),
                u64::from_le_bytes(*cc),
                u64::from_le_bytes(*dc),
            );
            *dst_w = w.to_le_bytes();
        }
        if rem > 0 {
            let aw = read_u64_le(a.bytes(), full * 8);
            let bw = read_u64_le(b.bytes(), full * 8);
            let cw = read_u64_le(c.bytes(), full * 8);
            let dw = read_u64_le(d.bytes(), full * 8);
            write_tail(&mut out, full, rem, f(aw, bw, cw, dw));
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let cb = BitChunks::new(b.bytes(), b.offset(), len);
        let cc = BitChunks::new(c.bytes(), c.offset(), len);
        let cd = BitChunks::new(d.bytes(), d.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for ((((dst_w, aw), bw), cw), dw) in dst
            .iter_mut()
            .zip(ca.iter())
            .zip(cb.iter())
            .zip(cc.iter())
            .zip(cd.iter())
        {
            *dst_w = f(aw, bw, cw, dw).to_le_bytes();
        }
        if rem > 0 {
            write_tail(
                &mut out,
                full,
                rem,
                f(
                    ca.remainder_bits(),
                    cb.remainder_bits(),
                    cc.remainder_bits(),
                    cd.remainder_bits(),
                ),
            );
        }
    }
    finish_raw_bits(out, len)
}

#[inline]
fn map_words_counted_1(
    len: usize,
    a: BitSlice<'_>,
    f: impl Fn(u64) -> u64,
) -> Option<(BitBuf, usize)> {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    let mut ones = 0usize;
    if a.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        for (d, ac) in dst.iter_mut().zip(src_a) {
            let w = f(u64::from_le_bytes(*ac));
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let w = f(read_u64_le(a.bytes(), full * 8)) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for (d, aw) in dst.iter_mut().zip(ca.iter()) {
            let w = f(aw);
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let w = f(ca.remainder_bits()) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    }
    (ones > 0).then(|| (finish_raw_bits(out, len), ones))
}

#[inline]
fn map_words_counted_2(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    f: impl Fn(u64, u64) -> u64,
) -> Option<(BitBuf, usize)> {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    let mut ones = 0usize;
    if a.offset() == 0 && b.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        let src_b = &b.bytes().as_chunks::<8>().0[..full];
        for ((d, ac), bc) in dst.iter_mut().zip(src_a).zip(src_b) {
            let w = f(u64::from_le_bytes(*ac), u64::from_le_bytes(*bc));
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let aw = read_u64_le(a.bytes(), full * 8);
            let bw = read_u64_le(b.bytes(), full * 8);
            let w = f(aw, bw) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let cb = BitChunks::new(b.bytes(), b.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for ((d, aw), bw) in dst.iter_mut().zip(ca.iter()).zip(cb.iter()) {
            let w = f(aw, bw);
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let w = f(ca.remainder_bits(), cb.remainder_bits()) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    }
    (ones > 0).then(|| (finish_raw_bits(out, len), ones))
}

#[inline]
fn map_words_counted_3(
    len: usize,
    a: BitSlice<'_>,
    b: BitSlice<'_>,
    c: BitSlice<'_>,
    f: impl Fn(u64, u64, u64) -> u64,
) -> Option<(BitBuf, usize)> {
    let byte_len = len.div_ceil(8);
    let full = len / 64;
    let rem = len % 64;
    let mut out = vec![0u8; byte_len];
    let mut ones = 0usize;
    if a.offset() == 0 && b.offset() == 0 && c.offset() == 0 {
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        let src_a = &a.bytes().as_chunks::<8>().0[..full];
        let src_b = &b.bytes().as_chunks::<8>().0[..full];
        let src_c = &c.bytes().as_chunks::<8>().0[..full];
        for (((d, ac), bc), cc) in dst.iter_mut().zip(src_a).zip(src_b).zip(src_c) {
            let w = f(
                u64::from_le_bytes(*ac),
                u64::from_le_bytes(*bc),
                u64::from_le_bytes(*cc),
            );
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let aw = read_u64_le(a.bytes(), full * 8);
            let bw = read_u64_le(b.bytes(), full * 8);
            let cw = read_u64_le(c.bytes(), full * 8);
            let w = f(aw, bw, cw) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    } else {
        let ca = BitChunks::new(a.bytes(), a.offset(), len);
        let cb = BitChunks::new(b.bytes(), b.offset(), len);
        let cc = BitChunks::new(c.bytes(), c.offset(), len);
        let dst = &mut out.as_chunks_mut::<8>().0[..full];
        for (((d, aw), bw), cw) in dst.iter_mut().zip(ca.iter()).zip(cb.iter()).zip(cc.iter()) {
            let w = f(aw, bw, cw);
            ones += w.count_ones() as usize;
            *d = w.to_le_bytes();
        }
        if rem > 0 {
            let w = f(
                ca.remainder_bits(),
                cb.remainder_bits(),
                cc.remainder_bits(),
            ) & low_bits(rem as u32);
            ones += w.count_ones() as usize;
            let tail = &mut out[full * 8..];
            tail.copy_from_slice(&w.to_le_bytes()[..tail.len()]);
        }
    }
    (ones > 0).then(|| (finish_raw_bits(out, len), ones))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_handles_word_multiples_and_non_multiples() {
        for len in [0usize, 1, 63, 64, 65, 128, 130, 1024] {
            let mut act_b = BitBuilder::new(len);
            let mut active_indices = Vec::new();
            for i in 0..len {
                let on = i % 3 == 0 || i == len.saturating_sub(1);
                act_b.append(on);
                if on {
                    active_indices.push(i);
                }
            }
            let active = act_b.finish_bit_buf();

            for with_known in [false, true] {
                let mut val_b = BitBuilder::new(active_indices.len());
                let mut known_b = BitBuilder::new(active_indices.len());
                for (k, _) in active_indices.iter().enumerate() {
                    let is_known = !with_known || k % 3 != 0;
                    let is_true = is_known && (k % 2 == 0);
                    val_b.append(is_true);
                    known_b.append(is_known);
                }
                let sub = TruthMask::new(
                    val_b.finish_bit_buf(),
                    with_known.then(|| known_b.finish_bit_buf()),
                );
                let scattered = sub.scatter(active.mask());
                assert_eq!(scattered.val.len(), len);
                if let Some(ref k) = scattered.known {
                    assert_eq!(k.len(), len);
                }
                let mid = len / 2;
                let (head, tail) = scattered.split_at(mid);
                assert_eq!(head.val.len(), mid);
                assert_eq!(tail.val.len(), len - mid);
                for i in 0..len {
                    let (part, idx) = if i < mid {
                        (&head, i)
                    } else {
                        (&tail, i - mid)
                    };
                    assert_eq!(
                        part.val.mask().is_valid(idx),
                        scattered.val.mask().is_valid(i)
                    );
                    assert_eq!(
                        part.known.as_ref().map(|k| k.mask().is_valid(idx)),
                        scattered.known.as_ref().map(|k| k.mask().is_valid(i))
                    );
                }
                let dropped = scattered.clone().drop_known();
                assert!(dropped.known.is_none());
                assert_eq!(dropped.val.len(), len);
                for i in 0..len {
                    assert_eq!(
                        dropped.val.mask().is_valid(i),
                        scattered.val.mask().is_valid(i)
                    );
                }
                let mut src = 0usize;
                for i in 0..len {
                    if active.mask().is_valid(i) {
                        let expected_known = !with_known || !src.is_multiple_of(3);
                        let expected_true = expected_known && src.is_multiple_of(2);
                        assert_eq!(scattered.val.mask().is_valid(i), expected_true);
                        if let Some(ref k) = scattered.known {
                            assert_eq!(k.mask().is_valid(i), expected_known);
                        }
                        src += 1;
                    } else {
                        assert!(!scattered.val.mask().is_valid(i));
                        if let Some(ref k) = scattered.known {
                            assert!(k.mask().is_valid(i));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scatter_handles_dense_all_ones_zero_words_and_unaligned_slices() {
        // Mix of all-zero words, all-ones (`u64::MAX`) words, sparse words,
        // and trailing remainder bits, sliced at arbitrary bit offsets `0..8`.
        let total = 320usize;
        let mut raw_act = BitBuilder::new(total);
        for i in 0..total {
            let on = match i / 64 {
                0 => false,
                1 => true,
                2 => i % 5 == 0,
                3 => true,
                _ => i % 2 == 1,
            };
            raw_act.append(on);
        }
        let full_act = raw_act.finish_bit_buf();

        for bit_off in 0..8 {
            for len in [0usize, 1, 63, 64, 65, 192, 260, total - bit_off] {
                let act_buf = full_act.slice(bit_off, len).unwrap();
                let act = act_buf.mask();
                let active_n = act.valid_count();

                for with_known in [false, true] {
                    // Also offset sub_val / sub_known by `bit_off` to exercise unaligned BitWordStream.
                    let mut vb = BitBuilder::new(bit_off + active_n);
                    let mut kb = BitBuilder::new(bit_off + active_n);
                    vb.append_n(bit_off, true);
                    kb.append_n(bit_off, false);
                    for k in 0..active_n {
                        let is_known = !with_known || (k % 7 != 2);
                        let is_true = is_known && (k * 3 + 1).is_multiple_of(5);
                        vb.append(is_true);
                        kb.append(is_known);
                    }
                    let sub_val = vb.finish_bit_buf().into_slice(bit_off, active_n).unwrap();
                    let sub_known = with_known
                        .then(|| kb.finish_bit_buf().into_slice(bit_off, active_n).unwrap());
                    let scattered = TruthMask::new(sub_val, sub_known).scatter(act);
                    assert_eq!(scattered.val.len(), len);
                    let mut src = 0usize;
                    for i in 0..len {
                        if act.is_valid(i) {
                            let exp_known = !with_known || (src % 7 != 2);
                            let exp_true = exp_known && (src * 3 + 1).is_multiple_of(5);
                            assert_eq!(
                                scattered.val.mask().is_valid(i),
                                exp_true,
                                "val mismatch off={bit_off} len={len} i={i}"
                            );
                            if let Some(ref k) = scattered.known {
                                assert_eq!(
                                    k.mask().is_valid(i),
                                    exp_known,
                                    "known mismatch off={bit_off} len={len} i={i}"
                                );
                            }
                            src += 1;
                        } else {
                            assert!(!scattered.val.mask().is_valid(i));
                            if let Some(ref k) = scattered.known {
                                assert!(k.mask().is_valid(i));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn word_ops_and_narrow_active_match_pointwise_reference_aligned_and_unaligned() {
        let make_mask = |vals: &[Option<bool>], offset: usize, explicit_known: bool| -> TruthMask {
            let mut vb = BitBuilder::new(offset + vals.len());
            let mut kb = BitBuilder::new(offset + vals.len());
            vb.append_n(offset, true);
            kb.append_n(offset, false);
            for &v in vals {
                vb.append(v == Some(true));
                kb.append(v.is_some());
            }
            let val = vb.finish_bit_buf().into_slice(offset, vals.len()).unwrap();
            let known = if explicit_known || vals.iter().any(Option::is_none) {
                Some(kb.finish_bit_buf().into_slice(offset, vals.len()).unwrap())
            } else {
                None
            };
            TruthMask::new(val, known)
        };
        let to_vec = |m: &TruthMask| -> Vec<Option<bool>> {
            (0..m.val.len())
                .map(|i| {
                    let known = m.known.as_ref().is_none_or(|k| k.mask().is_valid(i));
                    if !known {
                        None
                    } else {
                        Some(m.val.mask().is_valid(i))
                    }
                })
                .collect()
        };

        for len in [0usize, 1, 7, 63, 64, 65, 130] {
            let a_vals: Vec<Option<bool>> = (0..len)
                .map(|i| match i % 5 {
                    0 => Some(true),
                    1 | 2 => Some(false),
                    _ => None,
                })
                .collect();
            let b_vals: Vec<Option<bool>> = (0..len)
                .map(|i| match i % 4 {
                    0 => Some(true),
                    1 => Some(false),
                    2 => Some(true),
                    _ => None,
                })
                .collect();
            let prev_bits: Vec<bool> = (0..len).map(|i| i % 3 != 1).collect();

            for (off_a, off_b, off_p) in [(0, 0, 0), (3, 0, 5), (0, 7, 2)] {
                let mut pb = BitBuilder::new(off_p + len);
                pb.append_n(off_p, true);
                for &b in &prev_bits {
                    pb.append(b);
                }
                let prev_buf = pb.finish_bit_buf().into_slice(off_p, len).unwrap();

                let a = make_mask(&a_vals, off_a, false);
                let b = make_mask(&b_vals, off_b, false);

                // NOT
                let not_got = to_vec(&make_mask(&a_vals, off_a, false).not());
                let not_exp: Vec<Option<bool>> = a_vals.iter().map(|v| v.map(|x| !x)).collect();
                assert_eq!(not_got, not_exp);

                // AND
                let and_got = to_vec(&a.and(&b));
                let and_exp: Vec<Option<bool>> = a_vals
                    .iter()
                    .zip(&b_vals)
                    .map(|(x, y)| match (x, y) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    })
                    .collect();
                assert_eq!(and_got, and_exp);

                // OR
                let or_got = to_vec(&a.or(&b));
                let or_exp: Vec<Option<bool>> = a_vals
                    .iter()
                    .zip(&b_vals)
                    .map(|(x, y)| match (x, y) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    })
                    .collect();
                assert_eq!(or_got, or_exp);

                // narrow_and_active_opt & narrow_or_active_opt
                for top in [false, true] {
                    for use_prev in [false, true] {
                        let prev = use_prev.then(|| prev_buf.mask());
                        let exp_and: Vec<bool> = (0..len)
                            .map(|i| {
                                let p = !use_prev || prev_bits[i];
                                let undecided = if top {
                                    a_vals[i] == Some(true)
                                } else {
                                    a_vals[i] != Some(false)
                                };
                                p && undecided
                            })
                            .collect();
                        let exp_and_cnt = exp_and.iter().filter(|&&x| x).count();
                        match a.narrow_and_active_opt(prev, top) {
                            None => assert_eq!(exp_and_cnt, 0),
                            Some((buf, cnt)) => {
                                assert_eq!(cnt, exp_and_cnt);
                                assert_eq!(buf.count_set(), exp_and_cnt);
                                for (i, &e) in exp_and.iter().enumerate() {
                                    assert_eq!(buf.mask().is_valid(i), e);
                                }
                            }
                        }

                        let exp_or: Vec<bool> = (0..len)
                            .map(|i| (!use_prev || prev_bits[i]) && a_vals[i] != Some(true))
                            .collect();
                        let exp_or_cnt = exp_or.iter().filter(|&&x| x).count();
                        match a.narrow_or_active_opt(prev) {
                            None => assert_eq!(exp_or_cnt, 0),
                            Some((buf, cnt)) => {
                                assert_eq!(cnt, exp_or_cnt);
                                assert_eq!(buf.count_set(), exp_or_cnt);
                                for (i, &e) in exp_or.iter().enumerate() {
                                    assert_eq!(buf.mask().is_valid(i), e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
