//! Dictionary interner for 4-, 8- and 16-byte values, which are equal when their bits are.
//!
//! Values whose range is small are looked up in a table indexed by `value - base`, and
//! other values in an open-addressing hash table that stores each value next to its key.

use super::bucket_table::Pow2Table;
use super::hash::{Seed, hash_short};
use crate::buffers::{InitCursor, try_extend_with};
use crate::prefetch::prefetch;
use par1_format::errors::{ParquetError, Result};
use par1_ir::Pod;
use std::mem::MaybeUninit;

/// Largest `max - min` of the values a direct table covers.
pub const DIRECT_MAX_SPAN: u64 = 1 << 18;

/// Values are looked up in blocks of this many.
const BLOCK: usize = 256;

/// Direct-table entry of an absent value.
const ABSENT: u32 = u32::MAX;

/// Direct-table key of a value outside the table.
const OUTSIDE: u32 = u32::MAX - 1;

/// Blocks with at least this many new values are inserted without branching on
/// whether each value is new.
const MANY_NEW: usize = BLOCK / 16;

/// Hash tables larger than this are prefetched from, as they likely miss the cache.
#[cfg(target_arch = "x86_64")]
const PREFETCH_TABLE_BYTES: usize = 256 << 10;
#[cfg(not(target_arch = "x86_64"))]
const PREFETCH_TABLE_BYTES: usize = 1 << 22;

/// Values ahead whose slot is prefetched.
#[cfg(target_arch = "x86_64")]
const PREFETCH_DISTANCE: usize = 12;
#[cfg(not(target_arch = "x86_64"))]
const PREFETCH_DISTANCE: usize = 8;

/// Probes longer than this many buckets make the table pick a new hash multiplier, at
/// most [`MAX_RESEEDS`] times per chunk.
///
/// Random multipliers spread most inputs evenly, but about 1% of them make probes of 10
/// or more buckets on sequential integers, against at most 2 or so otherwise.
const RESEED_PROBE: usize = 8;

const MAX_RESEEDS: u32 = 3;

mod sealed {
    use par1_format::errors::Result;

    use super::{Bits, FixedDictionary, FixedValue};

    pub trait BitsSealed: Sized {
        fn clear_dict(dict: &mut FixedDictionary<Self>)
        where
            Self: Bits;
        fn reserve_dict(dict: &mut FixedDictionary<Self>, additional: usize)
        where
            Self: Bits;
        fn intern_dict(
            dict: &mut FixedDictionary<Self>,
            values: &[Self],
            range: Option<(Self, Self)>,
            keys: &mut Vec<u32>,
        ) -> Result<()>
        where
            Self: Bits;
    }

    pub trait FixedValueSealed: Sized {
        fn intern_slice(
            dict: &mut FixedDictionary<Self::Bits>,
            values: &[Self],
            range: Option<(Self, Self)>,
            keys: &mut Vec<u32>,
        ) -> Result<()>
        where
            Self: FixedValue;
    }
}

/// The bit pattern of a 4-, 8- or 16-byte value: `u32`, `u64` or `u128`.
pub trait Bits: par1_ir::Pod + Eq + std::fmt::Debug + sealed::BitsSealed {
    /// Bytes per value.
    const WIDTH: usize;

    /// All zero bits.
    const ZERO: Self;

    /// A cache line of hash table slots.
    type Bucket: Lanes<Self>;

    /// `self - base`, wrapping.
    fn offset_from(self, base: Self) -> u64;

    /// `self + offset`, wrapping.
    fn add(self, offset: u64) -> Self;

    /// The bits, zero-extended.
    fn widen(self) -> u64;

    /// Appends the little-endian bytes of `self`.
    fn put_le(self, out: &mut Vec<u8>);

    /// Writes the little-endian bytes of `self` to `out`, which has `WIDTH` bytes.
    fn write_le(self, out: &mut [u8]);

    /// The value of `WIDTH` little-endian bytes.
    fn get_le(bytes: &[u8]) -> Self;
}

impl sealed::BitsSealed for u32 {
    #[inline(always)]
    fn clear_dict(dict: &mut FixedDictionary<Self>) {
        clear_u32(dict);
    }

    #[inline(always)]
    fn reserve_dict(dict: &mut FixedDictionary<Self>, additional: usize) {
        reserve_u32(dict, additional);
    }

    #[inline(always)]
    fn intern_dict(
        dict: &mut FixedDictionary<Self>,
        values: &[Self],
        range: Option<(Self, Self)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        intern_u32(dict, values, range, keys)
    }
}

impl Bits for u32 {
    const WIDTH: usize = 4;
    const ZERO: Self = 0;
    type Bucket = Bucket<u32, 8>;

    #[inline(always)]
    fn offset_from(self, base: Self) -> u64 {
        u64::from(self.wrapping_sub(base))
    }

    #[inline(always)]
    fn add(self, offset: u64) -> Self {
        self.wrapping_add(offset as u32)
    }

    #[inline(always)]
    fn widen(self) -> u64 {
        u64::from(self)
    }

    #[inline(always)]
    fn put_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn write_le(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn get_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().unwrap())
    }
}

impl sealed::BitsSealed for u64 {
    #[inline(always)]
    fn clear_dict(dict: &mut FixedDictionary<Self>) {
        clear_u64(dict);
    }

    #[inline(always)]
    fn reserve_dict(dict: &mut FixedDictionary<Self>, additional: usize) {
        reserve_u64(dict, additional);
    }

    #[inline(always)]
    fn intern_dict(
        dict: &mut FixedDictionary<Self>,
        values: &[Self],
        range: Option<(Self, Self)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        intern_u64(dict, values, range, keys)
    }
}

impl Bits for u64 {
    const WIDTH: usize = 8;
    const ZERO: Self = 0;
    type Bucket = Bucket<u64, 4>;

    #[inline(always)]
    fn offset_from(self, base: Self) -> u64 {
        self.wrapping_sub(base)
    }

    #[inline(always)]
    fn add(self, offset: u64) -> Self {
        self.wrapping_add(offset)
    }

    #[inline(always)]
    fn widen(self) -> u64 {
        self
    }

    #[inline(always)]
    fn put_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn write_le(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn get_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().unwrap())
    }
}

impl sealed::BitsSealed for u128 {
    #[inline(always)]
    fn clear_dict(dict: &mut FixedDictionary<Self>) {
        clear_u128(dict);
    }

    #[inline(always)]
    fn reserve_dict(dict: &mut FixedDictionary<Self>, additional: usize) {
        reserve_u128(dict, additional);
    }

    #[inline(always)]
    fn intern_dict(
        dict: &mut FixedDictionary<Self>,
        values: &[Self],
        range: Option<(Self, Self)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        intern_u128(dict, values, range, keys)
    }
}

/// For 9- to 16-byte values. Only the hash table is meant for them: callers pass no
/// ranges, so offsets past `u64::MAX` saturate rather than wrap.
impl Bits for u128 {
    const WIDTH: usize = 16;
    const ZERO: Self = 0;
    type Bucket = Bucket<u128, 3>;

    #[inline(always)]
    fn offset_from(self, base: Self) -> u64 {
        u64::try_from(self.wrapping_sub(base)).unwrap_or(u64::MAX)
    }

    #[inline(always)]
    fn add(self, offset: u64) -> Self {
        // Offsets are below 2^63 in magnitude, and negative ones wrap as `u64`
        self.wrapping_add(offset as i64 as i128 as u128)
    }

    #[inline(always)]
    fn widen(self) -> u64 {
        let p = u128::from(self as u64 ^ 0x243f_6a88_85a3_08d3)
            * u128::from((self >> 64) as u64 ^ 0x1319_8a2e_0370_7344);
        (p as u64) ^ ((p >> 64) as u64)
    }

    #[inline(always)]
    fn put_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn write_le(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn get_le(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().unwrap())
    }
}

/// A value interned by its bit pattern: `i32`, `u32` and `f32` as `u32`, `i64`,
/// `u64` and `f64` as `u64`, `u128` and `i128` as `u128`, and byte arrays of 9 to
/// 16 bytes as the `u128` they are in big-endian order.
pub trait FixedValue: Copy + sealed::FixedValueSealed {
    /// The bit pattern type.
    type Bits: Bits;

    /// The bit pattern, which for numbers is also their PLAIN encoding in
    /// little-endian order.
    fn bits(self) -> Self::Bits;
}

macro_rules! fixed_value {
    ($($t:ty => $bits:ty, $to:expr;)*) => {$(
        impl sealed::FixedValueSealed for $t {
            #[inline]
            fn intern_slice(
                dict: &mut FixedDictionary<$bits>,
                values: &[Self],
                range: Option<(Self, Self)>,
                keys: &mut Vec<u32>,
            ) -> Result<()> {
                let raw = <Self as Pod>::cast_pod_slice::<$bits>(values);
                <$bits as sealed::BitsSealed>::intern_dict(
                    dict,
                    raw,
                    range.map(|(lo, hi)| (lo.bits(), hi.bits())),
                    keys,
                )
            }
        }

        impl FixedValue for $t {
            type Bits = $bits;

            #[inline(always)]
            fn bits(self) -> $bits {
                $to(self)
            }
        }
    )*};
}

fixed_value! {
    u32 => u32, |v| v;
    i32 => u32, i32::cast_unsigned;
    f32 => u32, f32::to_bits;
    u64 => u64, |v| v;
    i64 => u64, i64::cast_unsigned;
    f64 => u64, f64::to_bits;
    u128 => u128, |v| v;
    i128 => u128, i128::cast_unsigned;
}

macro_rules! fixed_bytes {
    ($($w:literal)*) => {$(
        impl sealed::FixedValueSealed for [u8; $w] {
            #[inline]
            fn intern_slice(
                dict: &mut FixedDictionary<u128>,
                values: &[Self],
                range: Option<(Self, Self)>,
                keys: &mut Vec<u32>,
            ) -> Result<()> {
                intern_be_bytes_u128(
                    dict,
                    $w,
                    values.as_flattened(),
                    range.map(|(lo, hi)| (lo.bits(), hi.bits())),
                    keys,
                )
            }
        }

        impl FixedValue for [u8; $w] {
            type Bits = u128;

            #[inline(always)]
            fn bits(self) -> u128 {
                let mut b = [0u8; 16];
                b[16 - $w..].copy_from_slice(&self);
                u128::from_be_bytes(b)
            }
        }
    )*};
}

fixed_bytes!(9 10 11 12 13 14 15);

impl sealed::FixedValueSealed for [u8; 16] {
    #[inline]
    fn intern_slice(
        dict: &mut FixedDictionary<u128>,
        values: &[Self],
        range: Option<(Self, Self)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        dict.intern_bits(values, range.map(|(lo, hi)| (lo.bits(), hi.bits())), keys)
    }
}

impl FixedValue for [u8; 16] {
    type Bits = u128;

    #[inline(always)]
    fn bits(self) -> u128 {
        u128::from_be_bytes(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strategy {
    Empty,
    Direct,
    Hash,
}

mod bucket;

use bucket::{Bucket, Lanes, MAX_BITS, MIN_BITS};

/// Table of distinct 4-, 8-, or 16-byte values with keys in first-occurrence order, whose
/// dictionary page is built as values are inserted.
///
/// The same values in the same order produce the same keys and page however they are
/// split into calls of [`Self::intern`] and whatever ranges those calls pass.
#[derive(Debug)]
pub struct FixedDictionary<K: Bits> {
    mult: u64,
    strategy: Strategy,
    /// While direct, the key of `base + i` (or [`ABSENT`]) at each `i < covered`; all
    /// other entries [`ABSENT`]
    table: Vec<u32>,
    base: K,
    covered: usize,
    /// While hashing, `2^bits` buckets with at most half their slots used, probed
    /// linearly; otherwise all empty
    buckets: Vec<K::Bucket>,
    bits: u32,
    page: Vec<u8>,
    len: usize,
    max_probe: usize,
    /// Whether most values of the last hashed block were new
    mostly_new: bool,
    reseeds: u32,
}

impl<K: Bits> Default for FixedDictionary<K> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(never)]
fn clear_u32(dict: &mut FixedDictionary<u32>) {
    dict.clear_impl();
}

#[inline(never)]
fn clear_u64(dict: &mut FixedDictionary<u64>) {
    dict.clear_impl();
}

#[inline(never)]
fn clear_u128(dict: &mut FixedDictionary<u128>) {
    dict.clear_impl();
}

#[inline(never)]
fn reserve_u32(dict: &mut FixedDictionary<u32>, additional: usize) {
    dict.reserve_impl(additional);
}

#[inline(never)]
fn reserve_u64(dict: &mut FixedDictionary<u64>, additional: usize) {
    dict.reserve_impl(additional);
}

#[inline(never)]
fn reserve_u128(dict: &mut FixedDictionary<u128>, additional: usize) {
    dict.reserve_impl(additional);
}

#[inline(never)]
fn intern_u32(
    dict: &mut FixedDictionary<u32>,
    values: &[u32],
    range: Option<(u32, u32)>,
    keys: &mut Vec<u32>,
) -> Result<()> {
    dict.intern_bits(values, range, keys)
}

#[inline(never)]
fn intern_u64(
    dict: &mut FixedDictionary<u64>,
    values: &[u64],
    range: Option<(u64, u64)>,
    keys: &mut Vec<u32>,
) -> Result<()> {
    dict.intern_bits(values, range, keys)
}

#[inline(never)]
fn intern_u128(
    dict: &mut FixedDictionary<u128>,
    values: &[u128],
    range: Option<(u128, u128)>,
    keys: &mut Vec<u32>,
) -> Result<()> {
    dict.intern_bits(values, range, keys)
}

/// Chunk source feeding [`FixedDictionary::extend_interned_keys`], abstracting
/// over slice-backed and mapped value inputs.
trait ValueChunks<T> {
    fn total_len(&self) -> usize;
    fn next_chunk(&mut self, n: usize) -> &[T];
}

struct SliceChunks<'a, T>(&'a [T]);

impl<T> ValueChunks<T> for SliceChunks<'_, T> {
    #[inline(always)]
    fn total_len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn next_chunk(&mut self, n: usize) -> &[T] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }
}

struct BeBytesChunks<'a> {
    bytes: &'a [u8],
    width: usize,
    count: usize,
    at: usize,
    staged: [u128; BLOCK],
}

impl ValueChunks<u128> for BeBytesChunks<'_> {
    #[inline(always)]
    fn total_len(&self) -> usize {
        self.count
    }

    #[inline(always)]
    fn next_chunk(&mut self, n: usize) -> &[u128] {
        let chunk_bytes = &self.bytes[self.at..self.at + n * self.width];
        if self.width == 16 {
            for (dst, raw) in self.staged[..n]
                .iter_mut()
                .zip(chunk_bytes.as_chunks::<16>().0)
            {
                *dst = u128::from_be_bytes(*raw);
            }
        } else {
            let pad = 16 - self.width;
            for (dst, raw) in self.staged[..n]
                .iter_mut()
                .zip(chunk_bytes.chunks_exact(self.width))
            {
                let mut b = [0u8; 16];
                b[pad..].copy_from_slice(raw);
                *dst = u128::from_be_bytes(b);
            }
        }
        self.at += n * self.width;
        &self.staged[..n]
    }
}

#[inline(never)]
fn intern_be_bytes_u128(
    dict: &mut FixedDictionary<u128>,
    width: usize,
    bytes: &[u8],
    range: Option<(u128, u128)>,
    keys: &mut Vec<u32>,
) -> Result<()> {
    debug_assert!((9..=16).contains(&width));
    debug_assert!(bytes.len().is_multiple_of(width));
    let count = bytes.len() / width;
    if count == 0 {
        return Ok(());
    }
    dict.prepare_strategy(range)?;
    dict.extend_interned_keys(
        keys,
        BeBytesChunks {
            bytes,
            width,
            count,
            at: 0,
            staged: [0u128; BLOCK],
        },
    )
}

impl<K: Bits> FixedDictionary<K> {
    /// An empty dictionary with a fresh hash seed.
    pub fn new() -> Self {
        Self {
            mult: random_multiplier(),
            strategy: Strategy::Empty,
            table: Vec::new(),
            base: K::ZERO,
            covered: 0,
            buckets: Vec::new(),
            bits: 0,
            page: Vec::new(),
            len: 0,
            max_probe: 0,
            mostly_new: false,
            reseeds: 0,
        }
    }

    /// Removes all values, keeping the allocations.
    #[inline]
    pub fn clear(&mut self) {
        K::clear_dict(self);
    }

    fn clear_impl(&mut self) {
        match self.strategy {
            Strategy::Empty => {}
            Strategy::Direct => self.reset_table(),
            Strategy::Hash => self.reset_buckets(),
        }

        self.strategy = Strategy::Empty;
        self.page.clear();
        self.len = 0;
        self.max_probe = 0;
        self.mostly_new = false;
        self.reseeds = 0;
    }

    /// Number of distinct values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the dictionary has no values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The PLAIN-encoded dictionary page: every value, in key order.
    pub fn page_bytes(&self) -> &[u8] {
        &self.page
    }

    /// The value of `key`.
    ///
    /// # Panics
    ///
    /// If `key` is not less than [`Self::len`].
    pub fn value(&self, key: u32) -> K {
        let at = key as usize * K::WIDTH;
        K::get_le(&self.page[at..at + K::WIDTH])
    }

    /// The longest distance in buckets between a value's bucket and its hash position.
    ///
    /// Bounds the buckets any lookup inspects; it stays small for well-distributed
    /// hashes, so a large value means colliding input. Always 0 for a direct table.
    pub fn max_probe_len(&self) -> usize {
        self.max_probe
    }

    /// Whether values are looked up in the hash table rather than directly.
    pub fn is_hashed(&self) -> bool {
        self.strategy == Strategy::Hash
    }

    /// Makes room for `additional` more distinct values without growing the page or,
    /// unless values are looked up directly, the hash table.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        K::reserve_dict(self, additional);
    }

    fn reserve_impl(&mut self, additional: usize) {
        // Errors only for sizes that `intern` could not reach anyway
        let _ = self.page.try_reserve(additional.saturating_mul(K::WIDTH));

        if self.strategy != Strategy::Direct {
            // Errors only past the table's maximum size, which `intern` reports
            let _ = self.ensure_capacity(additional);
        }
    }

    /// Interns `values`, appending one key per value to `keys`.
    ///
    /// `range` is `Some((min, max))` if every value lies in `min..=max`, compared as the
    /// signed or the unsigned integers of their bits: precisely, if
    /// `v - min <= max - min` in wrapping arithmetic on the bits. It decides whether
    /// values are looked up directly, and is only a hint: values outside it are still
    /// interned correctly, just slower. Floats should pass `None`.
    ///
    /// On error `keys` is unchanged, and the dictionary holds some of the values.
    #[inline]
    pub fn intern<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        range: Option<(T, T)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        T::intern_slice(self, values, range, keys)
    }

    fn prepare_strategy(&mut self, range: Option<(K, K)>) -> Result<()> {
        match (self.strategy, range) {
            (Strategy::Empty, Some((lo, hi))) if hi.offset_from(lo) <= DIRECT_MAX_SPAN => {
                self.start_direct(lo, hi);
            }
            (Strategy::Empty, _) => {
                self.strategy = Strategy::Hash;
                self.ensure_capacity(0)?;
            }
            (Strategy::Direct, Some((lo, hi))) => self.cover(lo, hi),
            _ => {}
        }
        Ok(())
    }

    fn intern_bits<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        range: Option<(K, K)>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        self.prepare_strategy(range)?;
        self.extend_interned_keys(keys, SliceChunks(values))
    }

    #[inline(always)]
    fn extend_interned_keys<T: FixedValue<Bits = K>>(
        &mut self,
        keys: &mut Vec<u32>,
        mut chunks: impl ValueChunks<T>,
    ) -> Result<()> {
        let count = chunks.total_len();
        try_extend_with(keys, count, |out| {
            let mut rem = count;
            while rem > 0 {
                let n = rem.min(BLOCK);
                let vals = chunks.next_chunk(n);
                assert_eq!(vals.len(), n);
                self.intern_block(vals, out)?;
                rem -= n;
            }
            Ok(())
        })
    }

    #[inline(always)]
    fn intern_block<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        out: &mut InitCursor<'_, u32>,
    ) -> Result<()> {
        if self.strategy == Strategy::Direct {
            let table = &self.table[..self.covered];
            let missing = find_direct(table, self.base, values, out);
            if missing > 0 {
                let dst = out.tail_mut(values.len());
                if missing >= MANY_NEW && !dst.contains(&OUTSIDE) {
                    self.insert_direct(values, dst);
                } else {
                    self.resolve(values, dst)?;
                }
            }
        } else {
            let before = self.len;

            if self.mostly_new {
                self.insert_block(values, out)?;
            } else if self.buckets.len() * size_of::<K::Bucket>() > PREFETCH_TABLE_BYTES {
                self.hash_block_prefetch(values, out)?;
            } else {
                self.hash_block(values, out)?;
            }

            self.mostly_new = (self.len - before) * 2 > values.len();

            if self.max_probe > RESEED_PROBE && self.reseeds < MAX_RESEEDS {
                self.reseed();
            }
        }

        Ok(())
    }

    /// Interns the values whose key in `out` is [`ABSENT`] or [`OUTSIDE`], in order.
    #[inline(never)]
    fn resolve<T: FixedValue<Bits = K>>(&mut self, values: &[T], out: &mut [u32]) -> Result<()> {
        for (v, o) in values.iter().zip(out) {
            if *o >= OUTSIDE {
                *o = self.intern_one(v.bits())?;
            }
        }

        Ok(())
    }

    fn intern_one(&mut self, v: K) -> Result<u32> {
        if self.strategy == Strategy::Direct {
            let mut offset = v.offset_from(self.base);
            if offset >= self.covered as u64 {
                self.cover(v, v);
                offset = v.offset_from(self.base);
            }
            if self.strategy == Strategy::Direct {
                let slot = &mut self.table[offset as usize];
                if *slot == ABSENT {
                    *slot = self.len as u32;
                    self.push(v);
                }
                return Ok(self.table[offset as usize]);
            }
        }

        self.find_or_insert(v)
    }

    /// Interns `values`, which are all in the direct table, writing their keys to `out`.
    #[inline(never)]
    fn insert_direct<T: FixedValue<Bits = K>>(&mut self, values: &[T], out: &mut [u32]) {
        let start = self.page.len();
        self.page.resize(start + values.len() * K::WIDTH, 0);
        let page = &mut self.page[start..];
        let (table, base) = (self.table.as_mut_slice(), self.base);
        let first = self.len as u32;
        let mut new = 0;
        for (v, o) in values.iter().zip(out) {
            let v = v.bits();
            let entry = &mut table[v.offset_from(base) as usize];
            let is_new = *entry == ABSENT;
            let key = if is_new { first + new as u32 } else { *entry };
            *entry = key;
            *o = key;

            // Written for every value, but kept only for new ones
            v.write_le(&mut page[new * K::WIDTH..][..K::WIDTH]);
            new += usize::from(is_new);
        }

        self.page.truncate(start + new * K::WIDTH);
        self.len += new;
    }

    fn push(&mut self, v: K) {
        v.put_le(&mut self.page);
        self.len += 1;
    }

    fn start_direct(&mut self, lo: K, hi: K) {
        self.strategy = Strategy::Direct;
        self.base = lo;
        self.covered = hi.offset_from(lo) as usize + 1;

        if self.table.len() < self.covered {
            self.table.resize(self.covered, ABSENT);
        }
    }

    /// Widens the direct table to also cover `lo..=hi`, or switches to hashing if no
    /// table of at most [`DIRECT_MAX_SPAN`] does.
    fn cover(&mut self, lo: K, hi: K) {
        let span = hi.offset_from(lo);

        if lo.offset_from(self.base).saturating_add(span) < self.covered as u64 {
            return;
        }

        let base = self.base;
        let offsets = self
            .page
            .chunks_exact(K::WIDTH)
            .map(|v| K::get_le(v).offset_from(base));

        let (first, last) = offsets.fold((u64::MAX, 0), |(a, b), o| (a.min(o), b.max(o)));
        let (start, span) = if first > last {
            (lo, span)
        } else {
            union(base.add(first), base.add(last), lo, hi)
        };

        if span > DIRECT_MAX_SPAN {
            self.start_hash();
            return;
        }

        // Grow at least twofold, with room on both sides, so that ranges drifting or
        // spreading either way rebuild the table a logarithmic number of times
        let entries = (span + 1)
            .max(2 * self.covered as u64)
            .min(DIRECT_MAX_SPAN + 1);

        let base = start.add(((entries - 1 - span) / 2).wrapping_neg());
        self.reset_table();
        self.base = base;
        self.covered = entries as usize;

        if self.table.len() < self.covered {
            self.table.resize(self.covered, ABSENT);
        }

        for (k, v) in self.page.chunks_exact(K::WIDTH).map(K::get_le).enumerate() {
            self.table[v.offset_from(base) as usize] = k as u32;
        }
    }

    /// Makes the direct table all [`ABSENT`].
    fn reset_table(&mut self) {
        if self.len * 8 < self.covered {
            let base = self.base;
            for v in self.page.chunks_exact(K::WIDTH).map(K::get_le) {
                self.table[v.offset_from(base) as usize] = ABSENT;
            }
        } else {
            self.table[..self.covered].fill(ABSENT);
        }
    }

    #[cold]
    fn start_hash(&mut self) {
        self.reset_table();
        self.strategy = Strategy::Hash;

        if self.len > self.capacity() {
            self.buckets = Vec::new();
            // Cannot fail: a direct table holds at most `DIRECT_MAX_SPAN + 1` values
            let _ = self.ensure_capacity(0);
        } else {
            self.insert_all();
        }
    }

    /// Values the hash table holds at a load factor of one half.
    fn capacity(&self) -> usize {
        self.buckets.len() * K::Bucket::LANES / 2
    }

    /// Makes the hash table all empty.
    fn reset_buckets(&mut self) {
        if self.len * 8 < self.capacity() && self.max_probe <= 4 {
            // A value stays at or after its home bucket whatever else is removed
            let mask = self.buckets.len() - 1;

            for k in 0..self.len as u32 {
                let v = self.value(k);
                let mut pos = self.home(v);
                while !self.buckets[pos].remove(v) {
                    pos = (pos + 1) & mask;
                }
            }
        } else {
            self.buckets.fill(K::Bucket::default());
        }
    }

    fn ensure_capacity(&mut self, additional: usize) -> Result<()> {
        let needed = self.len.saturating_add(additional);

        if needed <= self.capacity() && !self.buckets.is_empty() {
            return Ok(());
        }

        let slots = |bits: u32| K::Bucket::LANES << bits;
        let mut bits = self.bits.max(MIN_BITS);
        while bits < MAX_BITS && needed > slots(bits) / 2 {
            bits += 1;
        }

        if needed > slots(bits) / 2 {
            return Err(ParquetError::general(
                "too many distinct values for the dictionary",
            ));
        }

        self.bits = bits;
        let large = (1 << bits) * size_of::<K::Bucket>() > PREFETCH_TABLE_BYTES;

        // Outside of hashing the buckets hold none of the values
        if large && self.strategy == Strategy::Hash && self.len > 0 && !self.buckets.is_empty() {
            let old = std::mem::replace(&mut self.buckets, vec![K::Bucket::default(); 1 << bits]);
            self.reinsert(&old);
        } else {
            // Reuses the allocation, which for tables that fit in cache costs more to
            // replace than inserting from the page in key order
            self.buckets.clear();
            self.buckets.resize(1 << bits, K::Bucket::default());
            self.insert_all();
        }

        Ok(())
    }

    /// Rebuilds the hash table with a new multiplier, after probes got long.
    #[cold]
    fn reseed(&mut self) {
        self.reseeds += 1;
        self.mult = random_multiplier();
        self.buckets.fill(K::Bucket::default());
        self.insert_all();
    }

    /// Inserts every value of `old`, a smaller table holding all of them, into the empty
    /// hash table.
    ///
    /// Bucket positions are the top bits of the hash, so values of consecutive old
    /// buckets land in consecutive new ones, and the table is written in order.
    fn reinsert(&mut self, old: &[K::Bucket]) {
        let buckets = self.buckets.as_mut_slice();
        let (mask, shift, mult) = (buckets.len() - 1, 64 - self.bits, self.mult);
        let mut max_probe = 0;
        for b in old {
            for l in 0..K::Bucket::LANES {
                let (v, key) = b.get(l);
                if key == 0 {
                    break;
                }
                let pos = (hash(v, mult) >> shift) as usize;
                max_probe = max_probe.max(place(buckets, mask, pos, v, key));
            }
        }

        self.max_probe = max_probe;
    }

    /// Inserts every value of the page into the empty hash table.
    fn insert_all(&mut self) {
        let buckets = self.buckets.as_mut_slice();
        let (mask, shift, mult) = (buckets.len() - 1, 64 - self.bits, self.mult);
        let mut max_probe = 0;
        let mut key = 1;
        let mut homes = [0; BLOCK];
        for block in self.page.chunks(BLOCK * K::WIDTH) {
            let values = block.chunks_exact(K::WIDTH).map(K::get_le);

            for (h, v) in homes.iter_mut().zip(values.clone()) {
                *h = (hash(v, mult) >> shift) as usize;
            }

            for (i, v) in values.enumerate() {
                if let Some(&h) = homes.get(i + PREFETCH_DISTANCE) {
                    prefetch(&buckets[h & mask]);
                }
                max_probe = max_probe.max(place(buckets, mask, homes[i], v, key));
                key += 1;
            }
        }

        self.max_probe = max_probe;
    }

    #[inline(always)]
    fn home(&self, v: K) -> usize {
        (hash(v, self.mult) >> (64 - self.bits)) as usize
    }

    /// Writes the keys of `values` to `out`, inserting new values.
    #[inline(never)]
    fn hash_block<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        out: &mut InitCursor<'_, u32>,
    ) -> Result<()> {
        let runs = looks_like_runs(values);
        let n = values.len();
        out.try_write_window(n, |sub| {
            while sub.len() < n {
                let i = sub.len();
                let _ = if runs {
                    self.find_run::<T, true>(&values[i..], sub)
                } else {
                    self.find_run::<T, false>(&values[i..], sub)
                };

                let i = sub.len();
                if i < n {
                    sub.push(self.find_or_insert(values[i].bits())?);
                }
            }
            Ok(())
        })
    }

    /// Like [`Self::hash_block`] for blocks of mostly new values, which are inserted
    /// without first looking for them in their home bucket.
    #[inline(never)]
    fn insert_block<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        out: &mut InitCursor<'_, u32>,
    ) -> Result<()> {
        self.ensure_capacity(values.len())?;
        let mut homes_buf = [MaybeUninit::<usize>::uninit(); BLOCK];
        let shift = 64 - self.bits;
        let mult = self.mult;
        let mut homes = InitCursor::new(&mut homes_buf);
        homes.write_map(values, |v| (hash(v.bits(), mult) >> shift) as usize);
        let homes = homes.as_slice();
        let values = &values[..homes.len()];

        out.write_with(values.len(), |i| {
            if let Some(&h) = homes.get(i + PREFETCH_DISTANCE) {
                prefetch(&self.buckets[h]);
            }
            self.probe(homes[i], values[i].bits())
        });

        Ok(())
    }

    /// Like [`Self::hash_block`], prefetching each value's bucket ahead of its lookup.
    #[inline(never)]
    fn hash_block_prefetch<T: FixedValue<Bits = K>>(
        &mut self,
        values: &[T],
        out: &mut InitCursor<'_, u32>,
    ) -> Result<()> {
        let mut hashes_buf = [MaybeUninit::<u64>::uninit(); BLOCK];
        let mult = self.mult;
        let mut hashes = InitCursor::new(&mut hashes_buf);
        hashes.write_map(values, |v| hash(v.bits(), mult));
        let hashes = hashes.as_slice();

        let n = values.len();
        out.try_write_window(n, |sub| {
            while sub.len() < n {
                let i = sub.len();
                let _ = self.find_run_prefetch(&values[i..], &hashes[i..], sub);
                let i = sub.len();
                if i < n {
                    sub.push(self.find_or_insert(values[i].bits())?);
                }
            }
            Ok(())
        })
    }

    /// Looks up values in their home bucket while they are found there, writing their
    /// keys to `out`; returns how many were found.
    ///
    /// With `RUNS`, a value equal to the one before it takes that one's key without a
    /// lookup, which costs a branch that only predicts well in runs.
    #[inline(always)]
    fn find_run<T: FixedValue<Bits = K>, const RUNS: bool>(
        &self,
        values: &[T],
        out: &mut InitCursor<'_, u32>,
    ) -> usize {
        let table = Pow2Table::new(&self.buckets, self.bits, MIN_BITS, MAX_BITS);
        let mult = self.mult;
        let (mut prev, mut prev_key) = (None, 0);

        out.write_while(values.len(), |i| {
            let v = values[i].bits();
            if RUNS && prev == Some(v) {
                return Some(prev_key);
            }
            let key = table.get_u64(hash(v, mult)).find(v).checked_sub(1)?;
            if RUNS {
                (prev, prev_key) = (Some(v), key);
            }
            Some(key)
        })
    }

    /// Like [`Self::find_run`], given the hashes.
    #[inline(always)]
    fn find_run_prefetch<T: FixedValue<Bits = K>>(
        &self,
        values: &[T],
        hashes: &[u64],
        out: &mut InitCursor<'_, u32>,
    ) -> usize {
        let table = Pow2Table::new(&self.buckets, self.bits, MIN_BITS, MAX_BITS);
        let n = values.len();
        let values = &values[..n];
        let hashes = &hashes[..n];
        for &h in &hashes[..n.min(PREFETCH_DISTANCE)] {
            prefetch(table.get_u64(h));
        }
        let pre_end = n.saturating_sub(PREFETCH_DISTANCE);
        if pre_end > 0 {
            let pre_v = &values[..pre_end];
            let pre_h = &hashes[..pre_end];
            let ahead = &hashes[PREFETCH_DISTANCE..PREFETCH_DISTANCE + pre_end];
            let head = out.write_while(pre_end, |i| {
                prefetch(table.get_u64(ahead[i]));
                table.get_u64(pre_h[i]).find(pre_v[i].bits()).checked_sub(1)
            });
            if head < pre_end {
                return head;
            }
        }
        let tail_v = &values[pre_end..];
        let tail_h = &hashes[pre_end..];
        pre_end
            + out.write_while(tail_v.len(), |j| {
                table
                    .get_u64(tail_h[j])
                    .find(tail_v[j].bits())
                    .checked_sub(1)
            })
    }

    /// Key of `v`, inserting it if new.
    #[inline(never)]
    fn find_or_insert(&mut self, v: K) -> Result<u32> {
        if self.len >= self.capacity() {
            self.ensure_capacity(1)?;
        }
        Ok(self.probe(self.home(v), v))
    }

    /// Key of `v`, searching from bucket `pos` and inserting it if new; the table has
    /// room for it.
    fn probe(&mut self, mut pos: usize, v: K) -> u32 {
        let mask = self.buckets.len() - 1;
        let mut dist = 0;
        loop {
            let b = &mut self.buckets[pos];
            let k = b.find(v);

            if k != 0 {
                return k - 1;
            }

            let used = b.used();

            if used < K::Bucket::LANES {
                let key = self.len as u32;
                b.set(used, v, key + 1);
                self.push(v);
                self.max_probe = self.max_probe.max(dist);
                return key;
            }

            pos = (pos + 1) & mask;
            dist += 1;
        }
    }
}

/// Puts `v` with key plus one `key` in the first bucket from `pos` with a free lane,
/// returning the distance from `pos`.
#[inline(always)]
fn place<K: Bits>(buckets: &mut [K::Bucket], mask: usize, mut pos: usize, v: K, key: u32) -> usize {
    let mut dist = 0;
    loop {
        let b = &mut buckets[pos];
        let used = b.used();

        if used < K::Bucket::LANES {
            b.set(used, v, key);
            return dist;
        }

        pos = (pos + 1) & mask;
        dist += 1;
    }
}

/// The shortest arc of bits holding `a_lo..=a_hi` and `b_lo..=b_hi`, as its start and
/// span; spans that wrap the whole circle saturate.
fn union<K: Bits>(a_lo: K, a_hi: K, b_lo: K, b_hi: K) -> (K, u64) {
    let (a_span, b_span) = (a_hi.offset_from(a_lo), b_hi.offset_from(b_lo));
    let from_a = a_span.max(b_lo.offset_from(a_lo).saturating_add(b_span));
    let from_b = b_span.max(a_lo.offset_from(b_lo).saturating_add(a_span));
    if from_a <= from_b {
        (a_lo, from_a)
    } else {
        (b_lo, from_b)
    }
}

/// Whether most values of a block equal the value before them, from a sample.
fn looks_like_runs<T: FixedValue>(values: &[T]) -> bool {
    const SAMPLES: usize = 8;
    let n = values.len();

    if n < 2 * SAMPLES {
        return false;
    }

    let equal = (0..SAMPLES)
        .filter(|k| {
            let i = k * (n / SAMPLES);
            values[i].bits() == values[i + 1].bits()
        })
        .count();

    equal * 4 >= SAMPLES * 3
}

/// A random odd multiplier for [`hash`].
fn random_multiplier() -> u64 {
    hash_short(0, 0, 0, &Seed::random()) | 1
}

/// Multiplicative hash, whose top bits are the bucket position.
#[inline(always)]
fn hash<K: Bits>(v: K, mult: u64) -> u64 {
    v.widen().wrapping_mul(mult)
}

/// Writes the direct-table keys of `values` to `out`: [`ABSENT`] for values that are not
/// in the table and [`OUTSIDE`] for values outside it; returns how many are either.
#[inline(never)]
fn find_direct<K: Bits, T: FixedValue<Bits = K>>(
    table: &[u32],
    base: K,
    values: &[T],
    out: &mut InitCursor<'_, u32>,
) -> usize {
    let len = table.len() as u64;
    let mut missing = 0usize;
    out.write_map(values, |v| {
        let offset = v.bits().offset_from(base);
        let k = if offset < len {
            table[offset as usize]
        } else {
            OUTSIDE
        };
        missing += usize::from(k >= OUTSIDE);
        k
    });
    missing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;
    use std::collections::HashMap;

    /// Keys in first-occurrence order.
    struct Model<K> {
        map: HashMap<K, u32>,
        order: Vec<K>,
    }

    impl<K: Bits + std::hash::Hash> Model<K> {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
                order: Vec::new(),
            }
        }

        fn key(&mut self, v: K) -> u32 {
            let next = self.order.len() as u32;
            *self.map.entry(v).or_insert_with(|| {
                self.order.push(v);
                next
            })
        }

        fn check(&self, dict: &FixedDictionary<K>) {
            assert_eq!(dict.len(), self.order.len());
            let mut page = Vec::new();
            for (key, &v) in self.order.iter().enumerate() {
                assert_eq!(dict.value(key as u32), v);
                v.put_le(&mut page);
            }

            assert_eq!(dict.page_bytes(), page.as_slice());
            let bits =
                (u32::BITS - (self.order.len() as u32).saturating_sub(1).leading_zeros()) as u8;
            assert_eq!(crate::rle::key_bit_width(dict.len()), bits);
        }
    }

    /// How [`intern_all`] passes ranges.
    #[derive(Debug, Clone, Copy)]
    enum Ranges {
        /// The signed min and max of each call
        Exact,
        None,
        /// A range of one value, which is wrong for most calls
        Wrong,
        /// The full signed range
        Full,
    }

    trait Int: FixedValue + Ord + std::fmt::Debug {
        const MIN: Self;
        const MAX: Self;
    }

    impl Int for i32 {
        const MIN: Self = i32::MIN;
        const MAX: Self = i32::MAX;
    }

    impl Int for i64 {
        const MIN: Self = i64::MIN;
        const MAX: Self = i64::MAX;
    }

    /// Interns `values` in calls of `call_len`, checking the keys against `model`, and
    /// returns the keys.
    fn intern_all<T: Int>(
        dict: &mut FixedDictionary<T::Bits>,
        model: &mut Model<T::Bits>,
        values: &[T],
        call_len: usize,
        ranges: Ranges,
    ) -> Vec<u32>
    where
        T::Bits: std::hash::Hash,
    {
        let mut keys = vec![u32::MAX];
        for chunk in values.chunks(call_len.max(1)) {
            let range = match ranges {
                Ranges::Exact => Some((*chunk.iter().min().unwrap(), *chunk.iter().max().unwrap())),
                Ranges::None => None,
                Ranges::Wrong => Some((chunk[0], chunk[0])),
                Ranges::Full => Some((T::MIN, T::MAX)),
            };

            dict.intern(chunk, range, &mut keys).unwrap();
        }

        assert_eq!(keys.len(), values.len() + 1);
        assert_eq!(keys[0], u32::MAX);

        for (&v, &k) in values.iter().zip(&keys[1..]) {
            assert_eq!(k, model.key(v.bits()), "value {v:?}");
        }

        model.check(dict);
        keys.remove(0);
        keys
    }

    fn check_all_splits<T: Int>(values: &[T]) -> Strategy
    where
        T::Bits: std::hash::Hash,
    {
        let mut reference = None;
        let mut strategy = Strategy::Empty;
        let call_lens = or_miri(
            vec![1, 7, 255, 256, 257, 4096, values.len()],
            vec![values.len()],
        );
        let range_modes: &[Ranges] = or_miri(
            &[Ranges::Exact, Ranges::None, Ranges::Wrong, Ranges::Full],
            &[Ranges::Exact, Ranges::None, Ranges::Wrong],
        );
        for call_len in call_lens {
            for &ranges in range_modes {
                let mut dict = FixedDictionary::new();
                let mut model = Model::new();
                let keys = intern_all(&mut dict, &mut model, values, call_len, ranges);
                let result = (keys, dict.page_bytes().to_vec());

                match &reference {
                    None => reference = Some(result),
                    Some(r) => assert!(*r == result, "{call_len} {ranges:?}"),
                }

                if call_len == values.len() && matches!(ranges, Ranges::Exact) {
                    strategy = dict.strategy;
                }
            }
        }

        strategy
    }

    #[test]
    fn random_against_model() {
        let mut rng = StdRng::seed_from_u64(7);
        let cases = or_miri(
            vec![
                (1, 1, 1u64),
                (1000, 3, 10),
                (5000, 100, 100),
                (5000, 100, 1 << 40),
                (20_000, 5000, 70_000),
                (20_000, 20_000, u64::MAX),
                (3000, 3000, 30_000),
            ],
            vec![
                (1, 1, 1u64),
                (40, 3, 10),
                (40, 20, 100),
                (40, 20, 1 << 40),
                (60, 40, 70_000),
                (60, 60, u64::MAX),
                (40, 40, 30_000),
            ],
        );
        for (n, distinct, spread) in cases {
            let pool: Vec<i64> = (0..distinct)
                .map(|_| rng.random_range(0..=spread / 2) as i64 - (spread / 4) as i64)
                .collect();

            let values: Vec<i64> = (0..n)
                .map(|_| pool[rng.random_range(0..distinct)])
                .collect();

            check_all_splits(&values);
            let values: Vec<i32> = values.iter().map(|&v| v as i32).collect();
            check_all_splits(&values);
        }
    }

    #[test]
    fn strategy_follows_range() {
        let dense: Vec<i64> = (0..or_miri(10_000, 65))
            .map(|i| (i * 7919) % 1000 - 500)
            .collect();
        assert_eq!(check_all_splits(&dense), Strategy::Direct);
        // Under Miri still spans the direct-table boundary (avoid reallocating
        // the 262 144-entry direct table three times in one test).
        let repeats = or_miri(300, 8);
        let at_limit: Vec<i64> = [0, DIRECT_MAX_SPAN as i64, 5, 0].repeat(repeats);
        if cfg!(miri) {
            let mut dict = FixedDictionary::new();
            let mut model = Model::new();
            intern_all(
                &mut dict,
                &mut model,
                &at_limit,
                at_limit.len(),
                Ranges::Exact,
            );
            assert_eq!(dict.strategy, Strategy::Direct);
        } else {
            assert_eq!(check_all_splits(&at_limit), Strategy::Direct);
        }
        let over: Vec<i64> = [0, DIRECT_MAX_SPAN as i64 + 1, 5, 0].repeat(repeats);
        assert_eq!(check_all_splits(&over), Strategy::Hash);
        let repeats = or_miri(100, 12);
        let extremes: Vec<i64> = [i64::MIN, i64::MAX, 0, -1, 1, i64::MIN + 1].repeat(repeats);
        assert_eq!(check_all_splits(&extremes), Strategy::Hash);
        let extremes: Vec<i32> = [i32::MIN, i32::MAX, 0, -1, 1, i32::MAX - 1].repeat(repeats);
        assert_eq!(check_all_splits(&extremes), Strategy::Hash);

        // Signed ranges around zero are short arcs of the bits
        let half = or_miri(3000, 32);
        let around_zero: Vec<i32> = (-half..half).rev().collect();
        assert_eq!(check_all_splits(&around_zero), Strategy::Direct);
    }

    #[test]
    fn direct_table_widens_and_switches() {
        let mut dict = FixedDictionary::<u64>::new();
        let mut model = Model::new();
        let mut run = |dict: &mut FixedDictionary<u64>, values: &[i64], expect: Strategy| {
            intern_all(dict, &mut model, values, values.len(), Ranges::Exact);
            assert_eq!(dict.strategy, expect, "{values:?}");
        };

        run(&mut dict, &[100, 110, 100], Strategy::Direct);

        // New maximum, then a new minimum below the base
        run(&mut dict, &[120, 105, 130], Strategy::Direct);
        run(&mut dict, &[50, 99, 100], Strategy::Direct);
        run(&mut dict, &[-1000, 40_000], Strategy::Direct);
        assert!(dict.covered <= DIRECT_MAX_SPAN as usize + 1);
        assert!(dict.covered > 41_000);

        // Exactly the largest span, from the current minimum
        run(
            &mut dict,
            &[-1000 + DIRECT_MAX_SPAN as i64],
            Strategy::Direct,
        );
        run(&mut dict, &[-1001], Strategy::Hash);
        run(
            &mut dict,
            &[100, 110, 1 << 50, -1001, i64::MIN],
            Strategy::Hash,
        );

        // Ranges are hints: wrong ones in direct mode still give the right keys
        dict.clear();
        let mut model = Model::new();
        intern_all(&mut dict, &mut model, &[5i64, 6, 7], 3, Ranges::Exact);
        intern_all(&mut dict, &mut model, &[1000i64, 4, 9], 3, Ranges::Wrong);
        assert_eq!(dict.strategy, Strategy::Direct);
        intern_all(
            &mut dict,
            &mut model,
            &[i64::MAX, i64::MIN, 6],
            3,
            Ranges::None,
        );

        // `MAX` and `MIN` are adjacent bits, but the table also covers 4..=1000
        assert_eq!(dict.strategy, Strategy::Hash);
        dict.clear();
        let mut model = Model::new();
        intern_all(
            &mut dict,
            &mut model,
            &[i64::MAX, i64::MAX],
            1,
            Ranges::Exact,
        );
        intern_all(
            &mut dict,
            &mut model,
            &[i64::MIN, i64::MAX - 3],
            1,
            Ranges::None,
        );
        assert_eq!(dict.strategy, Strategy::Direct);
        intern_all(&mut dict, &mut model, &[i64::MIN + 3, 0], 1, Ranges::None);
        assert_eq!(dict.strategy, Strategy::Hash);
    }

    #[test]
    fn widening_to_the_limit() {
        // Each call's range extends the last one's on both sides, ending at the largest
        // span: room left for growth on one side must not push the table past the limit
        let max = DIRECT_MAX_SPAN as i64;
        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        for (lo, hi) in [(30, max - 50), (5, max - 5), (0, max), (3, 7)] {
            let values: Vec<i64> = (0..64).map(|i| lo + (hi - lo) * i / 63).collect();
            intern_all(&mut dict, &mut model, &values, 64, Ranges::Exact);
            assert_eq!(dict.strategy, Strategy::Direct, "{lo} {hi}");
        }

        intern_all(&mut dict, &mut model, &[-1i64], 1, Ranges::Exact);
        assert_eq!(dict.strategy, Strategy::Hash);
    }

    #[test]
    fn random_walk() {
        // Ranges that spread a little on either side in every call
        let mut rng = StdRng::seed_from_u64(1);
        let mut v = 0i64;
        let values: Vec<i64> = (0..or_miri(300_000, 300))
            .map(|_| {
                v += rng.random_range(-3..=3);
                v
            })
            .collect();

        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        intern_all(&mut dict, &mut model, &values, 64, Ranges::Exact);
        assert_eq!(dict.strategy, Strategy::Direct);
    }

    #[test]
    fn drifting_range() {
        // Rising and falling ranges, each call a little outside the last. Under
        // Miri every 2048th value, which spans the same ranges
        let n = DIRECT_MAX_SPAN as i64;
        let step = or_miri(1, 16_384);
        let up: Vec<i64> = (0..4 * n).step_by(step).map(|i| i / 2 + i % 7).collect();
        let down: Vec<i64> = up.iter().map(|&v| -v).collect();
        let call_len = or_miri(1000, 4);

        for values in [up, down] {
            let mut dict = FixedDictionary::new();
            let mut model = Model::new();
            let (head, tail) = values.split_at(n as usize / step);
            intern_all(&mut dict, &mut model, head, call_len, Ranges::Exact);
            assert_eq!(dict.strategy, Strategy::Direct);
            intern_all(&mut dict, &mut model, tail, call_len, Ranges::Exact);
            assert_eq!(dict.strategy, Strategy::Hash);
            assert!(dict.max_probe_len() < 16, "{}", dict.max_probe_len());
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "fills a direct table of 2^18 values and hashes 150 000 more; the tables \
                  of over 4 MiB that only it reaches add no unsafe code but `prefetch` and \
                  `Bucket::find`, which the other tests run"
    )]
    fn many_distinct_and_clear() {
        // All of a direct table's span, then more than it can hold
        let full: Vec<i64> = (0..=DIRECT_MAX_SPAN as i64).rev().collect();
        let more: Vec<i64> = (0..150_000).map(|i| i * 1_000_003 + 1).collect();
        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        intern_all(&mut dict, &mut model, &full, 4096, Ranges::Exact);
        assert_eq!(dict.strategy, Strategy::Direct);
        assert_eq!(dict.len(), DIRECT_MAX_SPAN as usize + 1);
        assert_eq!(
            u64::from(crate::rle::key_bit_width(dict.len())),
            DIRECT_MAX_SPAN.ilog2() as u64 + 1
        );
        intern_all(&mut dict, &mut model, &more, 4096, Ranges::Exact);
        assert_eq!(dict.strategy, Strategy::Hash);
        assert_eq!(dict.len(), DIRECT_MAX_SPAN as usize + 1 + 150_000 - 1);

        // Reuse with each strategy after the other
        for (values, strategy) in [
            (&more[..5000], Strategy::Hash),
            (&full[..10], Strategy::Direct),
            (&more[..100], Strategy::Hash),
            (&full[100..], Strategy::Direct),
            (&more[..], Strategy::Hash),
        ] {
            dict.clear();
            assert!(dict.is_empty());
            assert!(dict.table.iter().all(|&k| k == ABSENT));
            let mut model = Model::new();
            intern_all(&mut dict, &mut model, values, 1000, Ranges::Exact);
            assert_eq!(dict.strategy, strategy);
        }

        dict.clear();
        assert!(dict.buckets.iter().all(|b| b.used() == 0));
    }

    #[test]
    fn floats_by_bits() {
        let nan = f64::NAN.to_bits();
        let values = [
            0.0,
            -0.0,
            f64::NAN,
            f64::from_bits(nan | 1),
            f64::from_bits(nan | 1),
            -f64::NAN,
            f64::INFINITY,
            1.5,
            f64::NAN,
            0.0,
            -0.0,
        ];
        let mut dict = FixedDictionary::new();
        let mut keys = Vec::new();
        dict.intern(&values, None, &mut keys).unwrap();
        assert_eq!(keys, [0, 1, 2, 3, 3, 4, 5, 6, 2, 0, 1]);
        let page: Vec<u8> = values[..2]
            .iter()
            .chain(&values[2..4])
            .chain(&values[5..8])
            .flat_map(|v| v.to_le_bytes())
            .collect();

        assert_eq!(dict.page_bytes(), page.as_slice());
        let values = [
            0.0f32,
            -0.0,
            f32::NAN,
            f32::from_bits(f32::NAN.to_bits() ^ 2),
            0.0,
        ];
        let mut dict = FixedDictionary::new();
        let mut keys = Vec::new();
        dict.intern(&values, None, &mut keys).unwrap();
        assert_eq!(keys, [0, 1, 2, 3, 0]);

        // A range of floats is a range of bits, so ranges cannot make it wrong
        dict.intern(&values, Some((-0.0, 0.0)), &mut keys).unwrap();
        assert_eq!(keys[5..], [0, 1, 2, 3, 0]);
    }

    #[test]
    fn colliding_hashes() {
        // Force every value into one bucket: correctness must not depend on the hash
        let mut dict = FixedDictionary::<u64>::new();
        dict.strategy = Strategy::Hash;
        dict.ensure_capacity(2000).unwrap();
        let mut model = Model::new();
        let n = or_miri(1000u64, 40);
        for v in (0..n).chain(0..n).map(|v| v << 40) {
            assert_eq!(dict.probe(0, v), model.key(v));
        }

        model.check(&dict);
        // A chain of all the values, of a quarter as many buckets
        assert!(dict.max_probe_len() >= or_miri(200, 8));
        dict.clear();
        assert!(dict.buckets.iter().all(|b| b.used() == 0));
        let mut dict = FixedDictionary::<u32>::new();
        dict.strategy = Strategy::Hash;
        dict.ensure_capacity(300).unwrap();
        let mut model = Model::new();
        // From the last bucket on, so that the probes wrap
        let n = or_miri(300, 40);
        for v in (0..n).chain(0..n) {
            let pos = dict.buckets.len() - 1;
            assert_eq!(dict.probe(pos, v), model.key(v));
        }

        model.check(&dict);
    }

    #[test]
    fn reseeds_on_long_probes() {
        // Under Miri parts of less than a block
        let part_len = or_miri(1000, 24);
        let values: Vec<i64> = (0..5 * part_len as i64).map(|i| i * 1_000_003).collect();
        let mut dict = FixedDictionary::new();

        // So that no growth recomputes the probe lengths
        dict.reserve(values.len());
        let mut model = Model::new();
        let first = &values[..part_len];
        intern_all(&mut dict, &mut model, first, part_len, Ranges::None);

        for round in 1..=MAX_RESEEDS + 1 {
            let (mult, before) = (dict.mult, dict.reseeds);

            // As if the last block had probed far
            dict.max_probe = RESEED_PROBE + 1;
            let part = &values[round as usize * part_len..][..part_len];
            intern_all(&mut dict, &mut model, part, part_len, Ranges::None);

            // About 1% of multipliers probe far on these values by themselves,
            // which may use up reseeds early
            assert!(dict.reseeds >= (before + 1).min(MAX_RESEEDS));
            assert!(dict.reseeds <= MAX_RESEEDS);
            assert_eq!(dict.mult != mult, before < MAX_RESEEDS);
        }

        assert_eq!(dict.reseeds, MAX_RESEEDS);
        intern_all(
            &mut dict,
            &mut model,
            &values,
            or_miri(333, 33),
            Ranges::None,
        );
        dict.clear();
        assert_eq!(dict.reseeds, 0);
    }

    #[test]
    fn structured_values_spread() {
        // Patterns that defeat weak hashes: values differing only in high bits, in a few
        // middle bits, by large strides, and floats of round numbers
        // Under Miri smaller families, each interned once
        let (most, rounds) = or_miri((50_000, 8), (64, 1));
        let mut families: Vec<(String, Vec<u64>)> = Vec::new();
        for shift in [0, 8, 16, 24, 32, 40, 48, 52, 56, 60] {
            let n = (1u64 << (64 - shift).min(16)).min(most);
            families.push((
                format!("k << {shift}"),
                (0..n).map(|k| k << shift).collect(),
            ));
        }

        for stride in [1000u64, 86_400_000_000, 1 << 20, (1 << 32) + 1, 3 << 40] {
            families.push((
                format!("k * {stride}"),
                (0..most).map(|k| k * stride).collect(),
            ));
        }

        families.push((
            "f64 integers".into(),
            (0..most).map(|k| (k as f64).to_bits()).collect(),
        ));
        families.push((
            "f64 cents".into(),
            (0..most).map(|k| (k as f64 / 100.0).to_bits()).collect(),
        ));
        families.push((
            "f64 powers".into(),
            (0..most.min(2000) as i32)
                .map(|k| 1.5f64.powi(k - 1000).to_bits())
                .collect(),
        ));
        families.push((
            "high and low".into(),
            (0..most).map(|k| (k << 48) | (k & 0xFF)).collect(),
        ));

        for (name, values) in &families {
            for _ in 0..rounds {
                let mut dict = FixedDictionary::<u64>::new();
                let mut keys = Vec::new();
                dict.intern(values, None, &mut keys).unwrap();
                assert_eq!(dict.len(), values.len(), "{name}");
                assert!(
                    dict.max_probe_len() <= RESEED_PROBE,
                    "{name}: {}",
                    dict.max_probe_len()
                );
            }
        }

        let f32s: Vec<f32> = (0..most as u32).map(|k| k as f32).collect();
        let shifted: Vec<u32> = (0..or_miri(65_536, most as u32)).map(|k| k << 16).collect();

        for values in [
            &f32s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            &shifted,
        ] {
            let mut dict = FixedDictionary::<u32>::new();
            let mut keys = Vec::new();
            dict.intern(values, None, &mut keys).unwrap();
            assert!(
                dict.max_probe_len() <= RESEED_PROBE,
                "{}",
                dict.max_probe_len()
            );
        }
    }

    #[test]
    fn wide_values_against_model() {
        let mut rng = StdRng::seed_from_u64(9);
        let mut dict = FixedDictionary::<u128>::new();
        let cases = or_miri(
            vec![(1, 1), (5000, 7), (20_000, 3000), (50_000, 50_000)],
            vec![(1, 1), (40, 7), (260, 128)],
        );
        for (n, distinct) in cases {
            let pool: Vec<u128> = (0..distinct)
                .map(|i| match i % 3 {
                    0 => rng.random(),
                    // Values that differ only in one half
                    1 => rng.random::<u64>() as u128,
                    _ => (rng.random::<u64>() as u128) << 64,
                })
                .collect();

            let values: Vec<u128> = (0..n)
                .map(|_| pool[rng.random_range(0..distinct)])
                .collect();

            let call_lens = if cfg!(miri) && n > 64 {
                vec![4096]
            } else {
                or_miri(vec![1, 300, 4096], vec![1, 4096])
            };
            for call_len in call_lens {
                dict.clear();
                let mut model = Model::new();
                let mut keys = Vec::new();
                for chunk in values.chunks(call_len) {
                    dict.intern(chunk, None, &mut keys).unwrap();
                }

                for (&v, &k) in values.iter().zip(&keys) {
                    assert_eq!(k, model.key(v));
                }

                model.check(&dict);
                assert!(dict.is_hashed());

                assert!(
                    dict.max_probe_len() <= RESEED_PROBE,
                    "{}",
                    dict.max_probe_len()
                );
            }
        }

        dict.clear();
        assert!(dict.buckets.iter().all(|b| b.used() == 0));
        let mut dict = FixedDictionary::<u128>::new();
        dict.strategy = Strategy::Hash;
        dict.ensure_capacity(300).unwrap();
        let mut model = Model::new();
        let n = or_miri(300u128, 60);
        for v in (0..n).chain(0..n).map(|v| v << 100) {
            assert_eq!(dict.probe(0, v), model.key(v));
        }

        model.check(&dict);
        assert_eq!(size_of::<Bucket<u128, 3>>(), 64);
    }

    #[test]
    fn empty_input() {
        let mut dict = FixedDictionary::<u32>::new();
        let mut keys = vec![9];
        dict.intern::<i32>(&[], Some((0, 10)), &mut keys).unwrap();
        dict.intern::<f32>(&[], None, &mut keys).unwrap();
        assert_eq!(keys, [9]);
        assert!(dict.is_empty());
        assert_eq!(dict.strategy, Strategy::Empty);
        assert_eq!(crate::rle::key_bit_width(dict.len()), 0);
        assert!(dict.page_bytes().is_empty());
        dict.reserve(usize::MAX);
        dict.reserve(1000);
        dict.intern(&[3u32, 3], None, &mut keys).unwrap();
        assert_eq!(keys, [9, 0, 0]);
        dict.clear();
        dict.clear();
        assert!(dict.is_empty());
    }

    #[test]
    fn hash_prefetch_and_boundary_lengths_match_model() {
        let distinct = or_miri(10_000usize, 128);
        let pool: Vec<u64> = (0..distinct)
            .map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .chain([
                0.0_f64.to_bits(),
                (-0.0_f64).to_bits(),
                0x7ff8_0000_0000_0001,
                0x7ff8_0000_0000_0002,
            ])
            .collect();
        let mut rng = StdRng::seed_from_u64(99);
        let mut values = Vec::with_capacity(pool.len() * 2);
        values.extend_from_slice(&pool);
        for _ in 0..pool.len() {
            values.push(pool[rng.random_range(0..pool.len())]);
        }

        let mut dict = FixedDictionary::<u64>::new();
        let mut model = Model::new();
        let mut keys = Vec::new();
        let splits = [
            0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 255, 256, 257, 513,
        ];
        let mut at = 0;
        for &step in splits.iter().cycle() {
            if at >= values.len() {
                break;
            }
            let end = (at + step).min(values.len());
            dict.intern(&values[at..end], None, &mut keys).unwrap();
            at = end;
        }
        for (&v, &k) in values.iter().zip(&keys) {
            assert_eq!(k, model.key(v));
        }
        model.check(&dict);
        assert!(dict.is_hashed());
    }
}
