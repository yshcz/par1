//! Value hashes of a column chunk for its bloom filter and distinct count:
//! the xxHash64 (seed 0) of the PLAIN encoding of every value.
//!
//! The filter is sized from the column's `ndv` and `fpp` and folded to its
//! target `fpp` when the chunk closes using [`Sbbf`]. Inserting a
//! value twice changes neither the filter nor the set of distinct hashes,
//! so a dictionary-encoded chunk inserts each dictionary value once when it
//! closes, and pages in the fallback encoding insert their values as they
//! are encoded. Values are hashed a block at a time, so that the hashes of
//! a block are computed independently of the inserts.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnPath;
use par1_kernel::bloom::hash_bytes;
use par1_kernel::plain::PlainValue;
#[cfg(not(target_endian = "little"))]
use par1_kernel::plain::encode_mapped;

use crate::options::WriteOptions;

/// Values hashed before their hashes are inserted.
const BLOCK: usize = 256;

/// The xxHash64 of the Parquet specification for bloom filters.
#[inline(always)]
fn hash(bytes: &[u8]) -> u64 {
    hash_bytes(bytes)
}

/// Hashes a `u64` that is already a hash as itself.
#[derive(Debug, Default)]
struct Identity(u64);

impl Hasher for Identity {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

type HashesSet = HashSet<u64, BuildHasherDefault<Identity>>;

/// What the column keeps of the hashes of a chunk's values.
#[derive(Debug)]
pub(crate) struct ChunkHashes {
    /// `ndv` and `fpp` of the bloom filter, if the column has one.
    bloom: Option<(u64, f64)>,
    /// Made on the first insert of a chunk.
    filter: Option<Sbbf>,
    /// The distinct hashes, if the column counts distinct values.
    distinct: Option<HashesSet>,
    hashes: Box<[u64; BLOCK]>,
    /// PLAIN bytes of a block of converted values (big-endian hosts).
    #[cfg(not(target_endian = "little"))]
    bytes: Vec<u8>,
}

/// Where hashes go.
struct Sink<'a> {
    filter: Option<&'a mut Sbbf>,
    distinct: Option<&'a mut HashesSet>,
}

impl Sink<'_> {
    #[inline]
    fn insert(&mut self, hashes: &[u64]) {
        if let Some(filter) = self.filter.as_deref_mut() {
            for &h in hashes {
                filter.insert_hash(h);
            }
        }

        if let Some(distinct) = self.distinct.as_deref_mut() {
            distinct.extend(hashes);
        }
    }
}

/// The bloom filter and distinct count of a chunk.
#[derive(Debug, Default)]
pub(crate) struct ChunkSummary {
    pub(crate) bloom_filter: Option<Sbbf>,
    /// `None` without values.
    pub(crate) distinct_count: Option<u64>,
}

impl ChunkHashes {
    /// Validates bloom-filter options for `path` without allocating hash state.
    pub(crate) fn validate(props: &WriteOptions, path: &ColumnPath) -> Result<()> {
        // `Sbbf::new_with_ndv_fpp`'s check, before the first filter is made.
        if let Some(bloom) = props.column_bloom_filter(path) {
            let fpp = bloom.fpp();
            if !(0.0..1.0).contains(&fpp) {
                return Err(ParquetError::general_fmt(format_args!(
                    "False positive probability must be between 0.0 and 1.0, got {fpp}"
                )));
            }
        }
        Ok(())
    }

    /// The hashes the column at `path` keeps, or `None` if it has no bloom
    /// filter and counts no distinct values. Returns an error for an `fpp`
    /// that [`Sbbf::new_with_ndv_fpp`] rejects.
    ///
    /// Pass `allow_bloom = false` for `BOOLEAN` columns, which do not emit
    /// Parquet Bloom filters (distinct counts still work when enabled).
    pub(crate) fn try_new(
        props: &WriteOptions,
        path: &ColumnPath,
        allow_bloom: bool,
    ) -> Result<Option<Box<Self>>> {
        Self::validate(props, path)?;
        let bloom = allow_bloom
            .then(|| {
                props
                    .column_bloom_filter(path)
                    .map(|p| (p.ndv().expect("column_bloom_filter resolves ndv"), p.fpp()))
            })
            .flatten();

        let distinct = props.row_group_distinct_counts();

        if bloom.is_none() && !distinct {
            return Ok(None);
        }

        Ok(Some(Box::new(Self {
            bloom,
            filter: None,
            distinct: distinct.then(HashesSet::default),
            hashes: Box::new([0; BLOCK]),
            #[cfg(not(target_endian = "little"))]
            bytes: Vec::new(),
        })))
    }

    /// Where the chunk's hashes go, its filter made if this is its first
    /// insert.
    fn parts(&mut self) -> Result<(Sink<'_>, &mut [u64; BLOCK])> {
        let filter = match (self.bloom, self.filter.take()) {
            (_, Some(f)) => Some(f),
            (Some((ndv, fpp)), None) => Some(Sbbf::new_with_ndv_fpp(ndv, fpp)?),
            (None, None) => None,
        };

        self.filter = filter;
        let sink = Sink {
            filter: self.filter.as_mut(),
            distinct: self.distinct.as_mut(),
        };

        Ok((sink, &mut self.hashes))
    }

    /// Inserts the PLAIN-encoded values `plain` of `width` bytes each.
    pub(crate) fn insert_fixed(&mut self, plain: &[u8], width: usize) -> Result<()> {
        if plain.is_empty() {
            return Ok(());
        }

        debug_assert!(width > 0 && plain.len().is_multiple_of(width));
        let (mut sink, hashes) = self.parts()?;

        match width {
            2 => insert_chunks::<2>(&mut sink, hashes, plain),
            4 => insert_chunks::<4>(&mut sink, hashes, plain),
            8 => insert_chunks::<8>(&mut sink, hashes, plain),
            12 => insert_chunks::<12>(&mut sink, hashes, plain),
            16 => insert_chunks::<16>(&mut sink, hashes, plain),
            _ => insert_values(&mut sink, hashes, plain.chunks_exact(width)),
        }

        Ok(())
    }

    /// Inserts `values`, physical values whose PLAIN encoding is their
    /// little-endian bytes.
    #[inline]
    pub(crate) fn insert_plain<P: PlainValue>(&mut self, values: &[P]) -> Result<()> {
        #[cfg(target_endian = "little")]
        {
            const { assert!(size_of::<P>() == P::WIDTH) };
            self.insert_fixed(par1_ir::Pod::as_pod_bytes(values), P::WIDTH)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut bytes = std::mem::take(&mut self.bytes);
            let mut result = Ok(());
            for block in values.chunks(BLOCK) {
                bytes.clear();
                encode_mapped(block, None, &mut bytes, P::plain_bytes);
                result = self.insert_fixed(&bytes, P::WIDTH);

                if result.is_err() {
                    break;
                }
            }

            self.bytes = bytes;
            result
        }
    }

    /// Inserts byte array values.
    #[inline]
    pub(crate) fn insert_bytes<'a>(
        &mut self,
        mut values: impl Iterator<Item = &'a [u8]>,
    ) -> Result<()> {
        self.insert_bytes_erased(&mut values)
    }

    #[inline(never)]
    fn insert_bytes_erased(&mut self, values: &mut dyn Iterator<Item = &[u8]>) -> Result<()> {
        let Some(first) = values.next() else {
            return Ok(());
        };
        let (mut sink, hashes) = self.parts()?;
        hashes[0] = hash(first);
        let mut n = 1usize;
        for v in values {
            if n == BLOCK {
                sink.insert(&hashes[..BLOCK]);
                n = 0;
            }
            hashes[n] = hash(v);
            n += 1;
        }
        sink.insert(&hashes[..n]);
        Ok(())
    }

    /// Inserts a boolean value, hashed as one byte (`0` or `1`).
    pub(crate) fn insert_bool(&mut self, value: bool) -> Result<()> {
        let (mut sink, _) = self.parts()?;
        sink.insert(&[hash(&[u8::from(value)])]);
        Ok(())
    }

    /// The chunk's bloom filter, if `bloom` and the column has one, folded
    /// to the target `fpp`, and its distinct count, if the column counts
    /// them, leaving this ready for the next chunk.
    ///
    /// `dictionary` is the number of values of the chunk's dictionary, if
    /// it has one, and `insert_dictionary` inserts them: they are distinct,
    /// so a chunk without other values counts them without hashing them.
    #[inline]
    pub(crate) fn finish(
        &mut self,
        bloom: bool,
        dictionary: Option<usize>,
        insert_dictionary: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<ChunkSummary> {
        let mut insert_dictionary = Some(insert_dictionary);
        self.finish_erased(bloom, dictionary, &mut |this| {
            insert_dictionary
                .take()
                .expect("insert_dictionary called once")(this)
        })
    }

    /// Finishes a fixed-width column chunk whose dictionary page (if any) stores
    /// contiguous `PLAIN` values of `width` bytes each.
    pub(super) fn finish_fixed(
        &mut self,
        bloom: bool,
        dictionary: Option<(&[u8], usize)>,
        width: usize,
    ) -> Result<ChunkSummary> {
        self.finish(bloom, dictionary.map(|(_, n)| n), |h| match dictionary {
            Some((values, _)) => h.insert_fixed(values, width),
            None => Ok(()),
        })
    }

    #[inline(never)]
    fn finish_erased(
        &mut self,
        bloom: bool,
        dictionary: Option<usize>,
        insert_dictionary: &mut dyn FnMut(&mut Self) -> Result<()>,
    ) -> Result<ChunkSummary> {
        let settings = self.bloom;

        if !bloom {
            self.bloom = None;
            self.filter = None;
        }

        let only_dictionary = self.distinct.as_ref().is_none_or(HashesSet::is_empty);
        let counted = dictionary.filter(|_| only_dictionary);
        let result = match dictionary {
            Some(_) if self.bloom.is_some() || !only_dictionary => {
                // Counted from the dictionary if it holds every value
                let distinct = match counted {
                    Some(_) => self.distinct.take(),
                    None => None,
                };

                let result = insert_dictionary(self);

                if distinct.is_some() {
                    self.distinct = distinct;
                }

                result
            }
            _ => Ok(()),
        };

        self.bloom = settings;
        result?;
        let distinct_count = match &mut self.distinct {
            None => None,
            Some(set) => {
                let n = counted.unwrap_or(set.len());
                set.clear();
                (n > 0).then_some(n as u64)
            }
        };

        let bloom_filter = (bloom && settings.is_some()).then(|| match self.filter.take() {
            Some(mut filter) => {
                filter.fold_to_target_fpp(settings.map_or(0.0, |(_, fpp)| fpp));
                filter
            }
            // An empty filter folds down to one empty block.
            None => Sbbf::new_with_num_of_bytes(0),
        });

        Ok(ChunkSummary {
            bloom_filter,
            distinct_count,
        })
    }

    /// Bytes of the chunk's filter and distinct hashes.
    pub(crate) fn memory_size(&self) -> usize {
        self.filter.as_ref().map_or(0, |f| 32 * f.num_blocks())
            + self.distinct.as_ref().map_or(0, |d| 8 * d.capacity())
    }

    /// Drops the values of the chunk.
    pub(crate) fn clear(&mut self) {
        self.filter = None;
        if let Some(d) = &mut self.distinct {
            d.clear();
        }
    }
}

/// Inserts the values `plain` of `W` bytes each.
#[inline]
fn insert_chunks<const W: usize>(sink: &mut Sink<'_>, hashes: &mut [u64; BLOCK], plain: &[u8]) {
    let (values, _) = plain.as_chunks::<W>();

    for block in values.chunks(BLOCK) {
        for (h, v) in hashes.iter_mut().zip(block) {
            *h = hash(v);
        }
        sink.insert(&hashes[..block.len()]);
    }
}

/// Inserts `values`, a block of hashes at a time.
#[inline]
fn insert_values<'a>(
    sink: &mut Sink<'_>,
    hashes: &mut [u64; BLOCK],
    mut values: impl Iterator<Item = &'a [u8]>,
) {
    loop {
        let mut n = 0;
        for (h, v) in hashes.iter_mut().zip(values.by_ref()) {
            *h = hash(v);
            n += 1;
        }
        sink.insert(&hashes[..n]);
        if n < BLOCK {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::options::BloomFilterOptions;

    /// `parquet`'s filter, the reference.
    use parquet::bloom_filter::Sbbf as Reference;

    fn bitset(filter: &Sbbf) -> Vec<u8> {
        let mut out = Vec::new();
        filter.encode_bitset(&mut out);
        out
    }

    fn reference_bitset(filter: &Reference) -> Vec<u8> {
        let mut out = Vec::new();
        filter.write_bitset(&mut out).unwrap();
        out
    }

    fn hashes(ndv: u64, fpp: f64, distinct: bool) -> ChunkHashes {
        let props = WriteOptions::new()
            .with_bloom_filter(Some(BloomFilterOptions::new().with_ndv(ndv).with_fpp(fpp)))
            .with_row_group_distinct_counts(distinct);

        *ChunkHashes::try_new(&props, &ColumnPath::from("c"), true)
            .unwrap()
            .unwrap()
    }

    fn finish(h: &mut ChunkHashes) -> ChunkSummary {
        h.finish(true, None, |_| Ok(())).unwrap()
    }

    #[test]
    fn matches_sbbf_insert() {
        for width in [1, 2, 3, 4, 8, 12, 16, 17] {
            for n in [0, 1, 255, 256, 257, 3000] {
                let plain: Vec<u8> = (0..n * width).map(|i| (i * 7 + i / 5) as u8).collect();
                let mut want = Reference::new_with_ndv_fpp(5000, 0.05).unwrap();
                let mut distinct = std::collections::HashSet::new();
                for v in plain.chunks_exact(width) {
                    want.insert(v);
                    distinct.insert(v);
                }

                want.fold_to_target_fpp(0.05);
                let count = (n > 0).then_some(distinct.len() as u64);

                let mut h = hashes(5000, 0.05, true);
                h.insert_fixed(&plain, width).unwrap();
                let s = finish(&mut h);
                assert_eq!(
                    bitset(&s.bloom_filter.unwrap()),
                    reference_bitset(&want),
                    "{width} {n}"
                );
                assert_eq!(s.distinct_count, count, "{width} {n}");

                h.insert_bytes(plain.chunks_exact(width)).unwrap();
                let s = finish(&mut h);
                assert_eq!(
                    bitset(&s.bloom_filter.unwrap()),
                    reference_bitset(&want),
                    "{width} {n}"
                );
                assert_eq!(s.distinct_count, count, "{width} {n}");
            }
        }

        let values: Vec<i64> = (0..1000).map(|i| i * 0x1234_5678_9abc).collect();
        let mut h = hashes(100, 0.01, false);
        h.insert_plain(&values).unwrap();
        let mut want = Reference::new_with_ndv_fpp(100, 0.01).unwrap();
        for v in &values {
            want.insert(v);
        }

        want.fold_to_target_fpp(0.01);
        let s = finish(&mut h);
        assert_eq!(bitset(&s.bloom_filter.unwrap()), reference_bitset(&want));
        assert_eq!(s.distinct_count, None);
        let mut h = hashes(100, 0.01, false);
        h.insert_bool(true).unwrap();
        let mut want = Reference::new_with_ndv_fpp(100, 0.01).unwrap();
        want.insert(&true);
        want.fold_to_target_fpp(0.01);
        assert_eq!(
            bitset(&finish(&mut h).bloom_filter.unwrap()),
            reference_bitset(&want)
        );
    }

    #[test]
    fn empty_filter_is_one_empty_block() {
        let mut h = hashes(1 << 20, 0.05, true);
        let mut want = Reference::new_with_ndv_fpp(1 << 20, 0.05).unwrap();
        want.fold_to_target_fpp(0.05);
        let s = finish(&mut h);
        assert_eq!(bitset(&s.bloom_filter.unwrap()), reference_bitset(&want));
        assert_eq!(reference_bitset(&want), vec![0; 32]);
        assert_eq!(s.distinct_count, None);
    }

    #[test]
    fn dictionary_values_count_without_other_values() {
        let dictionary: Vec<u8> = (0..40u8).collect();
        let insert = |h: &mut ChunkHashes| h.insert_fixed(&dictionary, 4);

        // Counted from the dictionary alone, or with the fallback values
        let mut h = hashes(100, 0.05, true);
        let s = h.finish(false, Some(10), |_| unreachable!()).unwrap();
        assert_eq!(
            (s.bloom_filter.is_none(), s.distinct_count),
            (true, Some(10))
        );
        h.insert_fixed(&dictionary[..8], 4).unwrap();
        h.insert_fixed(&[100; 8], 4).unwrap();
        let s = h.finish(false, Some(10), insert).unwrap();
        assert_eq!(
            (s.bloom_filter.is_none(), s.distinct_count),
            (true, Some(11))
        );
        let s = h.finish(true, Some(10), insert).unwrap();
        assert_eq!(
            (s.bloom_filter.is_some(), s.distinct_count),
            (true, Some(10))
        );
        let mut want = Reference::new_with_ndv_fpp(100, 0.05).unwrap();
        for v in dictionary.chunks(4) {
            want.insert(v);
        }

        want.fold_to_target_fpp(0.05);
        assert_eq!(bitset(&s.bloom_filter.unwrap()), reference_bitset(&want));
    }

    #[test]
    fn disallow_bloom_omits_filter_but_keeps_distinct_count() {
        let props_bloom_only =
            WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new()));
        assert!(
            ChunkHashes::try_new(&props_bloom_only, &ColumnPath::from("b"), false)
                .unwrap()
                .is_none()
        );

        let props_with_distinct = props_bloom_only.with_row_group_distinct_counts(true);
        let mut h = ChunkHashes::try_new(&props_with_distinct, &ColumnPath::from("b"), false)
            .unwrap()
            .unwrap();
        h.insert_bool(true).unwrap();
        h.insert_bool(false).unwrap();
        h.insert_bool(true).unwrap();
        let summary = h.finish(true, None, |_| Ok(())).unwrap();
        assert!(summary.bloom_filter.is_none());
        assert_eq!(summary.distinct_count, Some(2));
    }
}
