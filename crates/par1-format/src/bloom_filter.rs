//! The split block bloom filter (SBBF) of the Parquet format and its header.
//!
//! A filter is an array of 256-bit blocks of eight 32-bit words. A hash
//! picks a block with its upper 32 bits, and one bit in each word of it with
//! its lower 32 bits and the eight salts of the [specification].
//!
//! [specification]: https://github.com/apache/parquet-format/blob/master/BloomFilter.md

use std::io::Write;

use crate::errors::{ParquetError, Result};
use crate::thrift::{Decoder, FieldHeader, FieldType, MAX_I32_LEN, StructEncoder};

/// The salt of the specification, one per word of a block.
const SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

/// The minimum number of bytes of a bitset: one block.
pub const BITSET_MIN_LENGTH: usize = 32;
/// The maximum number of bytes of a bitset (128 MiB).
pub const BITSET_MAX_LENGTH: usize = 128 * 1024 * 1024;

/// Bytes of a block.
const BLOCK_LEN: usize = 32;

/// Eight words; aligned so that a block never straddles a cache line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(32))]
struct Block([u32; 8]);

impl Block {
    const ZERO: Self = Self([0; 8]);

    fn from_le_bytes(bytes: &[u8; BLOCK_LEN]) -> Self {
        let (words, _) = bytes.as_chunks::<4>();
        let mut block = Self::ZERO;
        for (w, b) in block.0.iter_mut().zip(words) {
            *w = u32::from_le_bytes(*b);
        }
        block
    }

    fn to_le_bytes(self) -> [u8; BLOCK_LEN] {
        let mut bytes = [0; BLOCK_LEN];
        for (b, w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.0) {
            *b = w.to_le_bytes();
        }
        bytes
    }

    fn or(self, other: Self) -> Self {
        let mut block = self;
        for (w, o) in block.0.iter_mut().zip(other.0) {
            *w |= o;
        }
        block
    }

    fn count_ones(self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
}

/// One bit in each word, picked by the lower 32 bits of a hash.
#[inline(always)]
fn mask(x: u32) -> [u32; 8] {
    SALT.map(|salt| 1 << (x.wrapping_mul(salt) >> 27))
}

/// The bits a filter needs for `ndv` values at `fpp` with eight hash
/// functions: `m = -k * n / ln(1 - fpp^(1/k))`, saturating.
fn num_of_bits_from_ndv_fpp(ndv: u64, fpp: f64) -> usize {
    let num_bits = -8.0 * ndv as f64 / (1.0 - fpp.powf(1.0 / 8.0)).ln();
    num_bits as usize
}

/// `num_bytes` within the bounds, rounded up to a power of two.
fn optimal_num_of_bytes(num_bytes: usize) -> usize {
    num_bytes
        .clamp(BITSET_MIN_LENGTH, BITSET_MAX_LENGTH)
        .next_power_of_two()
}

/// The `BloomFilterAlgorithm` union of the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BloomFilterAlgorithm {
    /// The split block algorithm, field 1.
    BLOCK,
}

/// The `BloomFilterHash` union of the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BloomFilterHash {
    /// xxHash64 with seed 0, field 1.
    XXHASH,
}

/// The `BloomFilterCompression` union of the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BloomFilterCompression {
    /// No compression, field 1.
    UNCOMPRESSED,
}

/// The Thrift `BloomFilterHeader` that precedes the bitset of a filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BloomFilterHeader {
    /// The length of the bitset in bytes.
    pub num_bytes: i32,
    /// The bloom filter algorithm.
    pub algorithm: BloomFilterAlgorithm,
    /// The hash function used to map values to blocks and bits.
    pub hash: BloomFilterHash,
    /// The compression applied to the bitset.
    pub compression: BloomFilterCompression,
}

impl BloomFilterHeader {
    /// The header of a bitset of `num_bytes` bytes.
    pub fn new(num_bytes: i32) -> Self {
        Self {
            num_bytes,
            algorithm: BloomFilterAlgorithm::BLOCK,
            hash: BloomFilterHash::XXHASH,
            compression: BloomFilterCompression::UNCOMPRESSED,
        }
    }

    /// The length of the bitset in bytes. Returns an error unless it is a
    /// multiple of 32 from [`BITSET_MIN_LENGTH`] to [`BITSET_MAX_LENGTH`].
    pub fn bitset_length(&self) -> Result<usize> {
        usize::try_from(self.num_bytes)
            .ok()
            .filter(|&n| {
                (BITSET_MIN_LENGTH..=BITSET_MAX_LENGTH).contains(&n) && n.is_multiple_of(BLOCK_LEN)
            })
            .ok_or_else(|| {
                ParquetError::General(format!(
                    "Bloom filter bitset length must be a multiple of 32 from \
                     {BITSET_MIN_LENGTH} to {BITSET_MAX_LENGTH}, got {}",
                    self.num_bytes
                ))
            })
    }

    /// Writes the header in the Thrift compact protocol.
    pub fn write<W: Write>(&self, mut writer: W) -> Result<()> {
        let mut buf = Vec::with_capacity(MAX_HEADER_LEN);
        encode_header(self, &mut buf);
        writer.write_all(&buf)?;
        Ok(())
    }

    /// Reads a header in the Thrift compact protocol from the start of
    /// `bytes`, and returns it with the number of bytes it took. Fields of
    /// the header it does not know are skipped; variants of its unions it
    /// does not know are an error. The bitset length is not checked here
    /// (see [`Self::bitset_length`]).
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut r = Decoder::new(bytes);
        let (mut num_bytes, mut algorithm, mut hash, mut compression) = (None, None, None, None);
        let mut last = 0;

        while let Some(f) = next_field(&mut r, &mut last)? {
            match (f.id, f.ty) {
                (1, FieldType::I32) => {
                    let v = r.i64()?;
                    num_bytes = Some(i32::try_from(v).map_err(|_| {
                        ParquetError::General(format!("Bloom filter num_bytes {v} is not an i32"))
                    })?);
                }
                (2, FieldType::Struct) => {
                    union(&mut r, "algorithm")?;
                    algorithm = Some(BloomFilterAlgorithm::BLOCK);
                }
                (3, FieldType::Struct) => {
                    union(&mut r, "hash")?;
                    hash = Some(BloomFilterHash::XXHASH);
                }
                (4, FieldType::Struct) => {
                    union(&mut r, "compression")?;
                    compression = Some(BloomFilterCompression::UNCOMPRESSED);
                }
                (1..=4, ty) => {
                    return Err(ParquetError::General(format!(
                        "Bloom filter header field {} has the Thrift type {}",
                        f.id, ty as u8
                    )));
                }
                (_, ty) => skip(&mut r, ty as u8, false, 0)?,
            }
        }

        let missing =
            |name: &str| ParquetError::General(format!("Bloom filter header has no {name}"));

        let header = Self {
            num_bytes: num_bytes.ok_or_else(|| missing("num_bytes"))?,
            algorithm: algorithm.ok_or_else(|| missing("algorithm"))?,
            hash: hash.ok_or_else(|| missing("hash"))?,
            compression: compression.ok_or_else(|| missing("compression"))?,
        };

        Ok((header, bytes.len() - r.remaining()))
    }
}

/// Bytes of a written header: field header and varint of `num_bytes`, and
/// thirteen bytes of three unions and the stop.
const MAX_HEADER_LEN: usize = 1 + MAX_I32_LEN + 13;

/// Appends `header` to `out`:
///
/// ```text
/// 0x15 varint     field 1, i32: num_bytes, zigzag
/// 0x1c 0x1c 0 0   field 2, struct: field 1, struct (empty), stop; stop
/// 0x1c 0x1c 0 0   field 3, likewise
/// 0x1c 0x1c 0 0   field 4, likewise
/// 0               stop
/// ```
fn encode_header(header: &BloomFilterHeader, out: &mut Vec<u8>) {
    let BloomFilterHeader {
        num_bytes,
        algorithm: BloomFilterAlgorithm::BLOCK,
        hash: BloomFilterHash::XXHASH,
        compression: BloomFilterCompression::UNCOMPRESSED,
    } = *header;

    let mut w = StructEncoder::new(out);
    w.i32(1, num_bytes);
    for id in 2..=4 {
        let mut union = w.begin_struct(id);
        union.empty_struct(1);
        union.end();
    }
    w.end();
}

/// The depth of nested structs and collections the header reader skips.
const MAX_DEPTH: u8 = 32;

/// The next field of a struct, or `None` at its end. A field header with
/// type 0 is the stop only as the byte 0.
fn next_field(r: &mut Decoder<'_>, last: &mut i16) -> Result<Option<FieldHeader>> {
    if let Some(&b) = r.as_slice().first()
        && b != 0
        && b & 0x0f == 0
    {
        return Err(invalid_type(0));
    }

    Ok(r.next_field(last)?)
}

fn invalid_type(ty: u8) -> ParquetError {
    ParquetError::General(format!(
        "Bloom filter header has the invalid Thrift type {ty}"
    ))
}

/// Reads a union whose only known variant is field 1, an empty struct.
fn union(r: &mut Decoder<'_>, name: &str) -> Result<()> {
    let mut last = 0;
    let mut found = false;
    while let Some(f) = next_field(r, &mut last)? {
        if (f.id, f.ty) != (1, FieldType::Struct) {
            return Err(ParquetError::NYI(format!(
                "Bloom filter {name} with field {} of Thrift type {}",
                f.id, f.ty as u8
            )));
        }

        skip(r, FieldType::Struct as u8, false, 1)?;
        found = true;
    }

    if !found {
        return Err(ParquetError::General(format!(
            "Bloom filter {name} has no variant"
        )));
    }

    Ok(())
}

/// Skips a value of the Thrift type `ty`; `element` if it is an element of
/// a collection, where a bool takes a byte. Unlike [`Decoder::skip`], the
/// element type of an empty collection is not checked.
fn skip(r: &mut Decoder<'_>, ty: u8, element: bool, depth: u8) -> Result<()> {
    if depth >= MAX_DEPTH {
        return Err(ParquetError::General(
            "Bloom filter header is nested too deeply".to_owned(),
        ));
    }

    match ty {
        1 | 2 if !element => {}
        1..=3 => {
            r.i8()?;
        }
        4..=6 => {
            r.varint()?;
        }
        7 => {
            r.double()?;
        }
        8 => {
            r.binary()?;
        }
        // Every element takes a byte at least, so the count is bounded by
        // the input.
        9 | 10 => {
            let b = r.i8()? as u8;
            let n = match b >> 4 {
                15 => r.varint()?,
                n => u64::from(n),
            };
            for _ in 0..n {
                skip(r, b & 0x0f, true, depth + 1)?;
            }
        }
        11 => {
            let n = r.varint()?;
            if n > 0 {
                let b = r.i8()? as u8;
                for _ in 0..n {
                    skip(r, b >> 4, true, depth + 1)?;
                    skip(r, b & 0x0f, true, depth + 1)?;
                }
            }
        }
        12 => {
            let mut last = 0;
            while let Some(f) = next_field(r, &mut last)? {
                skip(r, f.ty as u8, false, depth + 1)?;
            }
        }
        13 => r.skip(FieldType::Uuid)?,
        _ => return Err(invalid_type(ty)),
    }

    Ok(())
}

/// A split block bloom filter of one column chunk.
///
/// It always has a block at least, and at most [`BITSET_MAX_LENGTH`] bytes.
/// Hashes are inserted and checked with [`Self::insert_hash`] and
/// [`Self::check_hash`]; the specification hashes the PLAIN encoding of a
/// value with xxHash64 and seed 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sbbf {
    blocks: Vec<Block>,
}

impl Sbbf {
    /// An empty filter sized for `ndv` distinct values at the false positive
    /// probability `fpp`. Returns an error unless `0.0 <= fpp < 1.0`.
    pub fn new_with_ndv_fpp(ndv: u64, fpp: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&fpp) {
            return Err(ParquetError::General(format!(
                "False positive probability must be between 0.0 and 1.0, got {fpp}"
            )));
        }

        let num_bits = num_of_bits_from_ndv_fpp(ndv, fpp);
        Ok(Self::new_with_num_of_bytes(num_bits / 8))
    }

    /// An empty filter of `num_bytes` bytes, rounded up to a power of two
    /// and bounded by [`BITSET_MIN_LENGTH`] and [`BITSET_MAX_LENGTH`].
    pub fn new_with_num_of_bytes(num_bytes: usize) -> Self {
        let num_blocks = optimal_num_of_bytes(num_bytes) / BLOCK_LEN;
        Self {
            blocks: vec![Block::ZERO; num_blocks],
        }
    }

    /// The filter of the bitset `bitset`, as written after a header. Returns
    /// an error unless its length is a multiple of 32 from
    /// [`BITSET_MIN_LENGTH`] to [`BITSET_MAX_LENGTH`].
    pub fn from_bitset(bitset: &[u8]) -> Result<Self> {
        let length = i32::try_from(bitset.len()).unwrap_or(i32::MAX);
        BloomFilterHeader::new(length).bitset_length()?;
        let (blocks, _) = bitset.as_chunks::<BLOCK_LEN>();

        Ok(Self {
            blocks: blocks.iter().map(Block::from_le_bytes).collect(),
        })
    }

    /// The filter of `header` and the bitset that follows it. Returns an
    /// error if the header's length is invalid or not that of `bitset`.
    pub fn from_header_and_bitset(header: &BloomFilterHeader, bitset: &[u8]) -> Result<Self> {
        let length = header.bitset_length()?;
        if length != bitset.len() {
            return Err(ParquetError::General(format!(
                "Bloom filter header gives {length} bytes, the bitset has {}",
                bitset.len()
            )));
        }

        Self::from_bitset(bitset)
    }

    /// The filter of `bytes`, a header followed by exactly its bitset.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (header, start) = BloomFilterHeader::decode(bytes)?;
        Self::from_header_and_bitset(&header, &bytes[start..])
    }

    /// The number of 32-byte blocks.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The block of `hash`: its upper 32 bits scaled to the number of blocks.
    #[inline(always)]
    fn block_index(&self, hash: u64) -> usize {
        // Fewer than 2^32 blocks, so the product does not overflow
        (((hash >> 32) * self.blocks.len() as u64) >> 32) as usize
    }

    /// Inserts a 64-bit hash.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        let i = self.block_index(hash);
        let block = &mut self.blocks[i].0;
        for (w, m) in block.iter_mut().zip(mask(hash as u32)) {
            *w |= m;
        }
    }

    /// Whether a hash may have been inserted: `false` if it was not, `true`
    /// if it was or for a false positive.
    #[inline]
    pub fn check_hash(&self, hash: u64) -> bool {
        let block = &self.blocks[self.block_index(hash)].0;
        let mut missing = 0;
        for (w, m) in block.iter().zip(mask(hash as u32)) {
            missing |= m & !w;
        }
        missing == 0
    }

    /// Folds the filter to the fewest blocks whose estimated false positive
    /// probability stays within `target_fpp`. Each fold ORs adjacent pairs
    /// of blocks, which keeps every inserted hash in the filter.
    pub fn fold_to_target_fpp(&mut self, target_fpp: f64) {
        let folds = self.num_folds_for_target_fpp(target_fpp);
        if folds == 0 {
            return;
        }

        let group = 1 << folds;
        self.blocks = self
            .blocks
            .chunks_exact(group)
            .map(|g| g.iter().fold(Block::ZERO, |a, &b| a.or(b)))
            .collect();
    }

    /// The most folds whose estimated false positive probability stays
    /// within `target_fpp`. With a fill `f` of the blocks, `k` folds fill
    /// them to `1 - (1 - f)^(2^k)`, and a check tests eight bits.
    fn num_folds_for_target_fpp(&self, target_fpp: f64) -> u32 {
        let len = self.blocks.len();
        if len < 2 {
            return 0;
        }

        // A filter has a power of two of blocks, except if read from a file;
        // then folding halves it as long as its length is even.
        let max_folds = len.trailing_zeros();
        let set_bits: u64 = self.blocks.iter().map(|b| u64::from(b.count_ones())).sum();
        if set_bits == 0 {
            return max_folds;
        }

        let fill = set_bits as f64 / (len as f64 * 256.0);
        let mut one_minus_fk = 1.0 - fill;
        let mut folds = 0;
        for _ in 0..max_folds {
            one_minus_fk *= one_minus_fk;
            if (1.0 - one_minus_fk).powi(8) > target_fpp {
                break;
            }
            folds += 1;
        }

        folds
    }

    /// The header of the filter.
    pub fn header(&self) -> BloomFilterHeader {
        // At most `BITSET_MAX_LENGTH` bytes
        BloomFilterHeader::new((self.blocks.len() * BLOCK_LEN) as i32)
    }

    /// Writes the header and then the bitset. Does not flush `writer`.
    pub fn write<W: Write>(&self, mut writer: W) -> Result<()> {
        self.header().write(&mut writer)?;
        self.write_bitset(writer)
    }

    /// Writes the bitset: the words of the blocks in order, little-endian.
    pub fn write_bitset<W: Write>(&self, mut writer: W) -> Result<()> {
        const BLOCKS: usize = 128;
        let mut buf = [[0; BLOCK_LEN]; BLOCKS];
        for blocks in self.blocks.chunks(BLOCKS) {
            for (b, block) in buf.iter_mut().zip(blocks) {
                *b = block.to_le_bytes();
            }
            writer.write_all(buf[..blocks.len()].as_flattened())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::bloom_filter::Sbbf as Reference;

    /// splitmix64
    fn hashes(seed: u64, n: usize) -> Vec<u64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            })
            .collect()
    }

    fn written(f: &Sbbf) -> Vec<u8> {
        let mut out = Vec::new();
        f.write(&mut out).unwrap();
        out
    }

    fn written_reference(f: &Reference) -> Vec<u8> {
        let mut out = Vec::new();
        f.write(&mut out).unwrap();
        out
    }

    fn bitset_reference(f: &Reference) -> Vec<u8> {
        let mut out = Vec::new();
        f.write_bitset(&mut out).unwrap();
        out
    }

    /// Inserts `inserted` into both, checks the written bytes and the checks
    /// of `inserted` and `probes` before and after folding to `fold`.
    fn compare(mut ours: Sbbf, mut theirs: Reference, inserted: &[u64], probes: &[u64], fold: f64) {
        for &h in inserted {
            ours.insert_hash(h);
            theirs.insert_hash(h);
        }

        for _ in 0..2 {
            assert_eq!(ours.num_blocks(), theirs.num_blocks());
            assert_eq!(written(&ours), written_reference(&theirs));
            let found = theirs.check_hashes(probes);
            for (i, &h) in probes.iter().enumerate() {
                assert_eq!(ours.check_hash(h), found.value(i), "{h:x}");
            }
            assert!(inserted.iter().all(|&h| ours.check_hash(h)));
            ours.fold_to_target_fpp(fold);
            theirs.fold_to_target_fpp(fold);
        }
    }

    #[test]
    fn header_bytes() {
        for num_bytes in [
            0,
            1,
            32,
            63,
            64,
            1 << 20,
            BITSET_MAX_LENGTH as i32,
            i32::MAX,
            -1,
            i32::MIN,
        ] {
            let mut buf = Vec::new();
            encode_header(&BloomFilterHeader::new(num_bytes), &mut buf);
            assert!(buf.len() <= MAX_HEADER_LEN);
            let (header, len) = BloomFilterHeader::decode(&buf).unwrap();
            assert_eq!((header.num_bytes, len), (num_bytes, buf.len()));
        }

        let one_block = written(&Sbbf::new_with_num_of_bytes(0));
        assert_eq!(
            one_block[..15],
            [21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0]
        );
    }

    #[test]
    fn ndv_fpp_sweep_matches_parquet() {
        let ndvs = [
            0,
            1,
            7,
            10,
            100,
            1000,
            4096,
            10_000,
            100_000,
            1_000_000,
            1 << 32,
            u64::MAX,
        ];
        let fpps = [
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            5e-324,
            1e-50,
            1e-10,
            0.001,
            0.01,
            0.05,
            0.1,
            0.5,
            0.9,
            0.999_999,
            1.0 - f64::EPSILON / 2.0,
            1.0,
            1.000_001,
            -1e-300,
            -0.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let probes = hashes(99, 2000);

        for ndv in ndvs {
            for fpp in fpps {
                let ours = Sbbf::new_with_ndv_fpp(ndv, fpp);
                let theirs = Reference::new_with_ndv_fpp(ndv, fpp);
                let (ours, theirs) = match (ours, theirs) {
                    (Err(a), Err(b)) => {
                        assert_eq!(a.to_string(), b.to_string());
                        continue;
                    }
                    (Ok(a), Ok(b)) => (a, b),
                    (a, b) => panic!("{ndv} {fpp}: {a:?} {b:?}"),
                };

                assert_eq!(ours.num_blocks(), theirs.num_blocks(), "{ndv} {fpp}");
                // The largest filters are compared in `edge_sizes`
                if ours.num_blocks() > 1 << 16 {
                    continue;
                }

                let n = ndv.min(3000) as usize;
                let fold = if (0.0..1.0).contains(&fpp) { fpp } else { 0.05 };
                compare(ours, theirs, &hashes(ndv ^ fpp.to_bits(), n), &probes, fold);
            }
        }
    }

    #[test]
    fn edge_sizes() {
        let probes = hashes(7, 1000);
        for num_bytes in [
            0,
            1,
            31,
            32,
            33,
            64,
            1000,
            1 << 20,
            BITSET_MAX_LENGTH - 1,
            BITSET_MAX_LENGTH,
            BITSET_MAX_LENGTH + 1,
            usize::MAX,
        ] {
            let ours = Sbbf::new_with_num_of_bytes(num_bytes);
            let theirs = Reference::new_with_num_of_bytes(num_bytes);
            assert_eq!(ours.num_blocks(), optimal_num_of_bytes(num_bytes) / 32);
            if num_bytes >= BITSET_MAX_LENGTH && num_bytes != BITSET_MAX_LENGTH + 1 {
                // the maximum, once with and once without inserts
                let inserted = if num_bytes == usize::MAX {
                    vec![]
                } else {
                    hashes(3, 10_000)
                };
                compare(ours, theirs, &inserted, &probes, 0.01);
            } else if num_bytes < BITSET_MAX_LENGTH - 1 {
                compare(ours, theirs, &hashes(num_bytes as u64, 500), &probes, 0.1);
            }
        }

        assert_eq!(Sbbf::new_with_num_of_bytes(0).num_blocks(), 1);
        assert_eq!(
            Sbbf::new_with_num_of_bytes(usize::MAX).num_blocks(),
            BITSET_MAX_LENGTH / 32
        );
        assert_eq!(
            Sbbf::new_with_ndv_fpp(u64::MAX, 1e-50)
                .unwrap()
                .num_blocks(),
            BITSET_MAX_LENGTH / 32
        );
    }

    #[test]
    fn folding_matches_parquet() {
        let probes = hashes(11, 3000);
        for num_bytes in [32, 64, 128, 1024, 1 << 16, 1 << 20] {
            for n in [0, 1, 100, 1000, 20_000] {
                for target in [
                    0.0,
                    1e-9,
                    0.001,
                    0.01,
                    0.05,
                    0.1,
                    0.3,
                    0.5,
                    1.0,
                    2.0,
                    -1.0,
                    f64::NAN,
                ] {
                    compare(
                        Sbbf::new_with_num_of_bytes(num_bytes),
                        Reference::new_with_num_of_bytes(num_bytes),
                        &hashes(n as u64 * 31 + num_bytes as u64, n),
                        &probes,
                        target,
                    );
                }
            }
        }
    }

    #[test]
    fn reads_what_parquet_wrote() {
        for (ndv, fpp, n) in [
            (0, 0.05, 0),
            (100, 0.01, 100),
            (10_000, 0.1, 20_000),
            (1_000_000, 0.001, 5000),
        ] {
            let inserted = hashes(ndv + 1, n);
            let mut theirs = Reference::new_with_ndv_fpp(ndv, fpp).unwrap();
            for &h in &inserted {
                theirs.insert_hash(h);
            }

            for _ in 0..2 {
                let bytes = written_reference(&theirs);
                let ours = Sbbf::from_bytes(&bytes).unwrap();
                assert_eq!(written(&ours), bytes);
                assert!(inserted.iter().all(|&h| ours.check_hash(h)));

                let (header, start) = BloomFilterHeader::decode(&bytes).unwrap();
                assert_eq!(header, ours.header());
                assert_eq!(header.bitset_length().unwrap(), bytes.len() - start);
                let from_parts = Sbbf::from_header_and_bitset(&header, &bytes[start..]).unwrap();
                assert_eq!(from_parts, ours);
                assert_eq!(Sbbf::from_bitset(&bitset_reference(&theirs)).unwrap(), ours);
                theirs.fold_to_target_fpp(fpp);
            }
        }

        // Bitsets that are not a power of two, as other writers may write.
        // `parquet` panics folding them; this folds them while their length
        // is even.
        let inserted = hashes(6, 100);
        let probes = hashes(8, 1000);
        for blocks in [3, 6, 12] {
            let bitset: Vec<u8> = hashes(5, blocks * 4)
                .iter()
                .flat_map(|h| (h & 0x1111_1111_1111_1111).to_le_bytes())
                .collect();
            let mut ours = Sbbf::from_bitset(&bitset).unwrap();
            let mut theirs = Reference::new(&bitset);
            for &h in &inserted {
                ours.insert_hash(h);
                theirs.insert_hash(h);
            }

            assert_eq!(written(&ours), written_reference(&theirs));
            let found = theirs.check_hashes(&probes);
            for (i, &h) in probes.iter().enumerate() {
                assert_eq!(ours.check_hash(h), found.value(i));
            }

            ours.fold_to_target_fpp(1.0);
            assert_eq!(ours.num_blocks(), 3);
            assert!(inserted.iter().all(|&h| ours.check_hash(h)));
        }
    }

    #[test]
    fn rejects_invalid_sizes() {
        for len in [0, 1, 31, 33, 48, 1000] {
            assert!(Sbbf::from_bitset(&vec![0; len]).is_err(), "{len}");
        }
        for len in [32, 96, 1024] {
            assert_eq!(
                Sbbf::from_bitset(&vec![0; len]).unwrap().num_blocks(),
                len / 32
            );
        }

        let max = vec![0xa5; BITSET_MAX_LENGTH];
        assert_eq!(
            Sbbf::from_bitset(&max).unwrap().num_blocks(),
            BITSET_MAX_LENGTH / 32
        );
        let mut over = max;
        over.extend([0; 32]);
        assert!(Sbbf::from_bitset(&over).is_err());

        for num_bytes in [
            0,
            -32,
            31,
            33,
            i32::MIN,
            i32::MAX,
            BITSET_MAX_LENGTH as i32 + 32,
        ] {
            assert!(
                BloomFilterHeader::new(num_bytes).bitset_length().is_err(),
                "{num_bytes}"
            );
        }

        let header = BloomFilterHeader::new(64);
        assert!(Sbbf::from_header_and_bitset(&header, &[0; 32]).is_err());
        assert!(Sbbf::from_header_and_bitset(&header, &[0; 96]).is_err());
        assert!(Sbbf::from_header_and_bitset(&header, &[0; 64]).is_ok());

        // Trailing or missing bytes after the header
        let mut bytes = written(&Sbbf::new_with_num_of_bytes(64));
        bytes.push(0);
        assert!(Sbbf::from_bytes(&bytes).is_err());
        bytes.truncate(bytes.len() - 2);
        assert!(Sbbf::from_bytes(&bytes).is_err());
    }

    #[test]
    fn parses_other_thrift_layouts() {
        let bitset = [0u8; 32];
        let parse = |header: &[u8]| {
            let mut bytes = header.to_vec();
            bytes.extend(bitset);
            Sbbf::from_bytes(&bytes)
        };

        // Fields in another order, long-form field ids, an unknown field of
        // each type, and fields inside the empty structs
        let reordered = [
            0x4c, 0x1c, 0, 0, // compression, field 4
            0x05, 0x02, 0x40, // num_bytes, long-form id 1
            0x0c, 0x06, 0x1c, 0x15, 0x02, 0, 0, // hash, id 3; XXHASH with a field
            0x0c, 0x04, 0x1c, 0x1c, 0, 0, 0, // algorithm, id 2; BLOCK with a struct
            0x01, 0x0a, 0x12, 0x13, 0x7f, // unknown bool (id 5), bool, byte
            0x14, 0x02, 0x15, 0x02, 0x16, 0x02, // i16, i32, i64
            0x17, 1, 2, 3, 4, 5, 6, 7, 8, // double
            0x18, 0x03, b'a', b'b', b'c', // binary
            0x19, 0x35, 0x02, 0x04, 0x06, // list of three i32
            0x1a, 0xf1, 0x02, 0x01, 0x02, // set of two bools, long count
            0x1b, 0x02, 0x85, 0x01, b'x', 0x02, 0x00, 0x04, // map of binary to i32
            0x1d, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, // uuid
            0x1c, 0x1c, 0x1c, 0, 0, 0, // nested structs
            0x00,
        ];
        assert_eq!(parse(&reordered).unwrap(), Sbbf::new_with_num_of_bytes(32));
        let (header, len) = BloomFilterHeader::decode(&reordered).unwrap();
        assert_eq!((header, len), (BloomFilterHeader::new(32), reordered.len()));

        let valid = [21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0];
        assert!(parse(&valid).is_ok());

        // Every truncation is an error
        for n in 0..valid.len() {
            assert!(BloomFilterHeader::decode(&valid[..n]).is_err(), "{n}");
        }

        let invalid: &[&[u8]] = &[
            // unknown algorithm variant
            &[21, 64, 28, 44, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // compression variant of another type
            &[21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 21, 0, 0, 0],
            // empty union
            &[21, 64, 28, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // missing compression
            &[21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // missing num_bytes
            &[44, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // num_bytes as an i64 field
            &[22, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // num_bytes beyond an i32
            &[
                21, 0x80, 0x80, 0x80, 0x80, 0x10, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0,
            ],
            // varint of 11 bytes
            &[
                21, 0xc0, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 28, 28, 0, 0,
                28, 28, 0, 0, 28, 28, 0, 0, 0,
            ],
            // unknown fields of the invalid types 14 and 0
            &[0x5e, 0, 21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            &[0x50, 21, 64, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
            // field id overflow
            &[0x0c, 0xfe, 0xff, 0x03, 0x00, 0x1c, 0, 0],
            // binary longer than the input
            &[0x58, 0xff, 0xff, 0xff, 0xff, 0x0f, 0],
            // a list claiming 2^63 elements
            &[
                0x59, 0xf3, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x02,
            ],
            // num_bytes of 64 for a bitset of 32
            &[21, 0x80, 0x01, 28, 28, 0, 0, 28, 28, 0, 0, 28, 28, 0, 0, 0],
        ];
        for (i, header) in invalid.iter().enumerate() {
            assert!(parse(header).is_err(), "{i}");
        }

        // Nesting beyond the depth limit
        let mut deep = vec![0x5c; 100];
        deep.extend([0; 101]);
        assert!(BloomFilterHeader::decode(&deep).is_err());
    }

    #[test]
    fn random_input_does_not_panic() {
        let valid = written(&Sbbf::new_with_num_of_bytes(32));
        let noise = hashes(1, 20_000);
        for (i, &h) in noise.iter().enumerate() {
            let mut bytes = valid.clone();
            if i % 2 == 0 {
                // flip a byte of the valid input
                let at = (h as usize) % bytes.len();
                bytes[at] = (h >> 32) as u8;
            } else {
                bytes = h.to_le_bytes()[..(h >> 61) as usize].to_vec();
                bytes.extend(&noise[i - 1].to_le_bytes());
            }

            if let (Ok(ours), Ok(theirs)) =
                (Sbbf::from_bytes(&bytes), Reference::from_bytes(&bytes))
            {
                assert_eq!(written(&ours), written_reference(&theirs));
            }
        }
    }
}
