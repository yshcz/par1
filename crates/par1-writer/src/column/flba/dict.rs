//! Dictionary interning of PLAIN `FIXED_LEN_BYTE_ARRAY` values.
//!
//! Values of up to 8 bytes are read as zero-padded little-endian `u32` or
//! `u64` integers, and values of 9 to 16 bytes as zero-extended big-endian
//! `u128` integers, which are equal when the values are; they are interned
//! with [`FixedDictionary`]: 2-byte `Float16` values always fit its direct
//! table. The big-endian integer of a 16-byte decimal is its `i128` value,
//! which is interned as it is. Longer values go to a simple open-addressing
//! table over the dictionary page. Either way the dictionary page is kept as
//! PLAIN `FIXED_LEN_BYTE_ARRAY` values, with no length prefixes.

use std::hash::BuildHasher;

use par1_format::errors::{ParquetError, Result};

use super::super::dictionary::Interner;
use super::input::by_width;
use par1_kernel::dict::hash::fold;
use par1_kernel::dict::{Bits, FixedDictionary, FixedValue};

/// Probe length, in buckets of [`FixedDictionary`] or slots of [`WideTable`],
/// that signals colliding input, abandoning the dictionary.
pub(crate) fn max_probe_len(width: usize) -> usize {
    if width <= 16 { 32 } else { 128 }
}

/// Reads PLAIN values of a fixed width into keys.
type LoadFn<K> = fn(&[u8], &mut Vec<K>);

macro_rules! load_fn {
    ($name:ident, $k:ty) => {
        fn $name<const W: usize>(values: &[u8], out: &mut Vec<$k>) {
            out.clear();
            out.extend(values.as_chunks::<W>().0.iter().map(|v| {
                let mut b = [0u8; size_of::<$k>()];
                b[..W].copy_from_slice(v);
                <$k>::from_le_bytes(b)
            }));
        }
    };
}

load_fn!(load_u32, u32);
load_fn!(load_u64, u64);

/// [`FixedDictionary`] of 9- to 16-byte values read as big-endian integers.
#[derive(Debug)]
struct BigEndian {
    dict: FixedDictionary<u128>,
    scratch: Vec<u128>,
}

impl BigEndian {
    fn intern_bytes(
        &mut self,
        values: &[u8],
        width: usize,
        page: &mut Vec<u8>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        if width == 16 {
            return self.intern_with(16, page, |d| {
                d.intern(values.as_chunks::<16>().0, None, keys)
            });
        }
        self.scratch.clear();
        let pad = 16 - width;
        self.scratch.extend(values.chunks_exact(width).map(|v| {
            let mut b = [0u8; 16];
            b[pad..].copy_from_slice(v);
            u128::from_be_bytes(b)
        }));
        let before = self.dict.len();
        let result = self.dict.intern(&self.scratch, None, keys);
        for v in self.dict.page_bytes()[before * 16..].as_chunks::<16>().0 {
            page.extend_from_slice(&u128::from_le_bytes(*v).to_be_bytes()[pad..]);
        }
        result
    }

    /// Interns values with `intern`, appending the new ones to `page`.
    fn intern_with(
        &mut self,
        width: usize,
        page: &mut Vec<u8>,
        intern: impl FnOnce(&mut FixedDictionary<u128>) -> Result<()>,
    ) -> Result<()> {
        let before = self.dict.len();
        let result = intern(&mut self.dict);

        // The dictionary's page holds the integers in little-endian order
        for v in self.dict.page_bytes()[before * 16..].as_chunks::<16>().0 {
            page.extend_from_slice(&u128::from_le_bytes(*v).to_be_bytes()[16 - width..]);
        }

        result
    }
}

/// [`FixedDictionary`] of the values read as keys `K`.
#[derive(Debug)]
struct Keyed<K: Bits> {
    dict: FixedDictionary<K>,
    load: LoadFn<K>,
    scratch: Vec<K>,
    /// Whether to pass the keys' range, for the direct table.
    ranged: bool,
}

impl<K: Bits + FixedValue<Bits = K> + Ord> Keyed<K> {
    fn new(load: LoadFn<K>, ranged: bool) -> Self {
        Self {
            dict: FixedDictionary::new(),
            load,
            scratch: Vec::new(),
            ranged,
        }
    }

    /// Interns `values`, appending the new ones to `page`.
    fn intern(
        &mut self,
        values: &[u8],
        width: usize,
        page: &mut Vec<u8>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        (self.load)(values, &mut self.scratch);
        let range = self
            .ranged
            .then(|| {
                let first = *self.scratch.first()?;
                Some(
                    self.scratch
                        .iter()
                        .fold((first, first), |(lo, hi), &k| (lo.min(k), hi.max(k))),
                )
            })
            .flatten();

        let before = self.dict.len();
        let result = self.dict.intern(&self.scratch, range, keys);

        for v in self.dict.page_bytes()[before * K::WIDTH..].chunks_exact(K::WIDTH) {
            page.extend_from_slice(&v[..width]);
        }

        result
    }
}

/// Open-addressing table of the keys of values longer than 16 bytes, which
/// are compared against the dictionary page.
#[derive(Debug)]
struct WideTable {
    /// Key plus one per slot, 0 if empty; at most half are used
    slots: Vec<u32>,
    bits: u32,
    seed: u64,
    max_probe: usize,
}

const WIDE_MIN_BITS: u32 = 6;

impl WideTable {
    fn new() -> Self {
        Self {
            slots: vec![0; 1 << WIDE_MIN_BITS],
            bits: WIDE_MIN_BITS,
            seed: std::collections::hash_map::RandomState::new()
                .hash_one(0x5eed_u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                | 1,
            max_probe: 0,
        }
    }

    #[inline]
    fn hash(&self, v: &[u8]) -> u64 {
        let mut h = self.seed;
        let (words, rest) = v.as_chunks::<8>();

        for w in words {
            h = fold(h ^ u64::from_le_bytes(*w), 0x9e37_79b9_7f4a_7c15);
        }

        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        fold(h ^ u64::from_le_bytes(tail), 0xff51_afd7_ed55_8ccd)
    }

    fn home(&self, v: &[u8]) -> usize {
        (self.hash(v).wrapping_mul(self.seed) >> (64 - self.bits)) as usize
    }

    /// Doubles the table, which holds the `len` values of `page`.
    fn grow(&mut self, page: &[u8], width: usize) -> Result<()> {
        if self.bits >= 31 {
            return Err(ParquetError::General(
                "too many distinct values for the dictionary".to_string(),
            ));
        }

        self.bits += 1;
        self.slots.clear();
        self.slots.resize(1 << self.bits, 0);
        self.max_probe = 0;
        let mask = self.slots.len() - 1;

        for (k, v) in page.chunks_exact(width).enumerate() {
            let mut pos = self.home(v);
            let mut dist = 0;
            while self.slots[pos] != 0 {
                pos = (pos + 1) & mask;
                dist += 1;
            }

            self.slots[pos] = k as u32 + 1;
            self.max_probe = self.max_probe.max(dist);
        }

        Ok(())
    }

    fn intern(
        &mut self,
        values: &[u8],
        width: usize,
        page: &mut Vec<u8>,
        keys: &mut Vec<u32>,
    ) -> Result<()> {
        let start = keys.len();

        for v in values.chunks_exact(width) {
            let len = page.len() / width;

            if 2 * (len + 1) > self.slots.len()
                && let Err(e) = self.grow(page, width)
            {
                keys.truncate(start);
                return Err(e);
            }

            let mask = self.slots.len() - 1;
            let mut pos = self.home(v);
            let mut dist = 0;
            let key = loop {
                match self.slots[pos] {
                    0 => {
                        self.slots[pos] = len as u32 + 1;
                        page.extend_from_slice(v);
                        self.max_probe = self.max_probe.max(dist);
                        break len as u32;
                    }
                    s => {
                        let k = (s - 1) as usize;
                        if &page[k * width..(k + 1) * width] == v {
                            break k as u32;
                        }
                    }
                }

                pos = (pos + 1) & mask;
                dist += 1;
            };

            keys.push(key);
        }

        Ok(())
    }

    fn clear(&mut self) {
        self.slots.fill(0);
        self.max_probe = 0;
    }
}

#[derive(Debug)]
enum Kernel {
    U32(Keyed<u32>),
    U64(Keyed<u64>),
    U128(BigEndian),
    Wide(WideTable),
}

/// Table of distinct `FIXED_LEN_BYTE_ARRAY` values with keys in
/// first-occurrence order, and their dictionary page.
#[derive(Debug)]
pub(crate) struct FlbaDictionary {
    width: usize,
    kernel: Kernel,
    page: Vec<u8>,
}

impl FlbaDictionary {
    /// An empty dictionary of values of `width` bytes, at least 1.
    pub(crate) fn new(width: usize) -> Self {
        debug_assert!(width > 0);

        // Each `by_width!` lists every width of its branch, as `width > 0`
        let kernel = if width <= 4 {
            Kernel::U32(Keyed::new(
                by_width!(width, load_u32, [1, 2, 3, 4]).unwrap(),
                true,
            ))
        } else if width <= 8 {
            Kernel::U64(Keyed::new(
                by_width!(width, load_u64, [5, 6, 7, 8]).unwrap(),
                true,
            ))
        } else if width <= 16 {
            Kernel::U128(BigEndian {
                dict: FixedDictionary::new(),
                scratch: Vec::new(),
            })
        } else {
            Kernel::Wide(WideTable::new())
        };

        Self {
            width,
            kernel,
            page: Vec::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.page.len() / self.width
    }

    /// The PLAIN-encoded dictionary page.
    pub(crate) fn page_bytes(&self) -> &[u8] {
        &self.page
    }

    pub(crate) fn max_probe_len(&self) -> usize {
        match &self.kernel {
            Kernel::U32(k) => k.dict.max_probe_len(),
            Kernel::U64(k) => k.dict.max_probe_len(),
            Kernel::U128(k) => k.dict.max_probe_len(),
            Kernel::Wide(t) => t.max_probe,
        }
    }

    /// Interns `values`, PLAIN values of the dictionary's width, appending
    /// one key per value to `keys`. On error `keys` is unchanged.
    pub(crate) fn intern(&mut self, values: &[u8], keys: &mut Vec<u32>) -> Result<()> {
        let (w, page) = (self.width, &mut self.page);

        match &mut self.kernel {
            Kernel::U32(k) => k.intern(values, w, page, keys),
            Kernel::U64(k) => k.intern(values, w, page, keys),
            Kernel::U128(k) => k.intern_bytes(values, w, page, keys),
            Kernel::Wide(t) => t.intern(values, w, page, keys),
        }
    }

    /// Interns the values of a dictionary of 16-byte decimals given as their
    /// `i128`s, appending one key per value to `keys`. On error `keys` is
    /// unchanged.
    pub(crate) fn intern_i128(&mut self, values: &[i128], keys: &mut Vec<u32>) -> Result<()> {
        match &mut self.kernel {
            Kernel::U128(k) if self.width == 16 => {
                k.intern_with(16, &mut self.page, |d| d.intern(values, None, keys))
            }
            _ => Err(ParquetError::General(format!(
                "cannot intern 16-byte decimals in a dictionary of {}-byte values",
                self.width
            ))),
        }
    }

    pub(crate) fn clear(&mut self) {
        match &mut self.kernel {
            Kernel::U32(k) => k.dict.clear(),
            Kernel::U64(k) => k.dict.clear(),
            Kernel::U128(k) => k.dict.clear(),
            Kernel::Wide(t) => t.clear(),
        }

        self.page.clear();
    }

    /// Makes room for `additional` more distinct values.
    pub(crate) fn reserve(&mut self, additional: usize) {
        let _ = self.page.try_reserve(additional.saturating_mul(self.width));

        match &mut self.kernel {
            Kernel::U32(k) => k.dict.reserve(additional),
            Kernel::U64(k) => k.dict.reserve(additional),
            Kernel::U128(k) => k.dict.reserve(additional),
            Kernel::Wide(_) => {}
        }
    }
}

impl Interner for FlbaDictionary {
    fn len(&self) -> usize {
        self.len()
    }
    fn page_bytes(&self) -> &[u8] {
        self.page_bytes()
    }
    fn max_probe_len(&self) -> usize {
        self.max_probe_len()
    }
    fn clear(&mut self) {
        self.clear();
    }
    fn reserve(&mut self, additional: usize) {
        self.reserve(additional);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;
    use std::collections::HashMap;

    #[test]
    fn matches_model_for_every_width() {
        let mut rng = StdRng::seed_from_u64(11);
        for width in [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 32, 33, 100] {
            for (n, distinct) in [(0, 1), (1, 1), (3000, 5), (20_000, 2000), (5000, 5000)] {
                let pool: Vec<Vec<u8>> = (0..distinct)
                    .map(|_| (0..width).map(|_| rng.random_range(0..4u8)).collect())
                    .collect();

                let values: Vec<u8> = (0..n)
                    .flat_map(|_| pool[rng.random_range(0..distinct)].clone())
                    .collect();

                let mut dict = FlbaDictionary::new(width);
                for _ in 0..2 {
                    dict.clear();
                    let mut keys = vec![];
                    for chunk in values.chunks(width * 777) {
                        dict.intern(chunk, &mut keys).unwrap();
                    }

                    let mut model: HashMap<&[u8], u32> = HashMap::new();
                    let mut page = vec![];
                    for (v, k) in values.chunks_exact(width).zip(&keys) {
                        let next = model.len() as u32;
                        let expected = *model.entry(v).or_insert_with(|| {
                            page.extend_from_slice(v);
                            next
                        });

                        assert_eq!(*k, expected, "{width}");
                    }

                    assert_eq!(keys.len(), n);
                    assert_eq!(dict.page_bytes(), page.as_slice(), "{width}");
                    assert_eq!(dict.len(), model.len());
                    assert!(dict.max_probe_len() <= max_probe_len(width));
                    dict.reserve(10);
                }
            }
        }
    }

    /// 16-byte decimals interned as `i128`s and as their big-endian bytes,
    /// in turns, have the keys and page of the bytes.
    #[test]
    fn i128_values_are_their_big_endian_bytes() {
        let mut rng = StdRng::seed_from_u64(12);
        let extremes = [i128::MIN, i128::MAX, 0, -1, 1, i128::MIN + 1, i128::MAX - 1];

        for distinct in [1, 7, 300, 5000] {
            let pool: Vec<i128> = (0..distinct)
                .map(|i| match i < extremes.len() {
                    true => extremes[i],
                    false => rng.random::<i128>() >> rng.random_range(0..127),
                })
                .collect();
            let values: Vec<i128> = (0..20_000)
                .map(|_| pool[rng.random_range(0..distinct)])
                .collect();

            let mut dict = FlbaDictionary::new(16);
            let mut keys = vec![];

            for (i, chunk) in values.chunks(1111).enumerate() {
                if i % 3 == 1 {
                    let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_be_bytes()).collect();
                    dict.intern(&bytes, &mut keys).unwrap();
                } else {
                    dict.intern_i128(chunk, &mut keys).unwrap();
                }
            }

            let mut model: HashMap<i128, u32> = HashMap::new();
            let mut page = vec![];
            for (v, k) in values.iter().zip(&keys) {
                let next = model.len() as u32;
                let expected = *model.entry(*v).or_insert_with(|| {
                    page.extend_from_slice(&v.to_be_bytes());
                    next
                });

                assert_eq!(*k, expected);
            }

            assert_eq!(keys.len(), values.len());
            assert_eq!(dict.page_bytes(), page.as_slice());
        }

        let mut keys = vec![];
        assert!(
            FlbaDictionary::new(12)
                .intern_i128(&[1], &mut keys)
                .is_err()
        );
        assert!(keys.is_empty());
    }
}
