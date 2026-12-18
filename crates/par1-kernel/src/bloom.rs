//! Hashing for Apache Parquet split block bloom filters: xxHash64 with seed 0
//! ([`XXHASH_SEED`]) over the PLAIN-encoded bytes of each value (for
//! `BYTE_ARRAY`, the raw value bytes without a length prefix).
//!
//! Pass the 64-bit hashes from [`hash_bytes`] directly to
//! [`par1_format::bloom_filter::Sbbf::insert_hash`] and
//! [`par1_format::bloom_filter::Sbbf::check_hash`].
//!
//! # Example
//!
//! ```
//! use par1_format::bloom_filter::Sbbf;
//! use par1_kernel::bloom::hash_bytes;
//!
//! let mut filter = Sbbf::new_with_ndv_fpp(128, 0.01)?;
//! filter.insert_hash(hash_bytes(b"parquet"));
//! filter.insert_hash(hash_bytes(&42_i32.to_le_bytes()));
//!
//! assert!(filter.check_hash(hash_bytes(b"parquet")));
//! assert!(filter.check_hash(hash_bytes(&42_i32.to_le_bytes())));
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

use twox_hash::XxHash64;

/// The seed required by the Parquet bloom filter specification.
pub const XXHASH_SEED: u64 = 0;

/// Computes the Parquet bloom filter hash (xxHash64, seed 0) of `bytes`.
///
/// Callers pass the PLAIN encoding of the physical value: little-endian bytes
/// for fixed-width numeric types, one byte (`0` or `1`) for `BOOLEAN`, 12 bytes
/// for `INT96`, and raw bytes without a 4-byte length prefix for `BYTE_ARRAY`.
#[inline(always)]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    XxHash64::oneshot(XXHASH_SEED, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_xxhash64_seed_zero_vectors() {
        // Canonical xxHash64 (seed = 0) test vectors from the xxHash reference suite.
        assert_eq!(hash_bytes(b""), 0xef46_db37_51d8_e999);
        assert_eq!(hash_bytes(b"a"), 0xd24e_c4f1_a98c_6e5b);
        assert_eq!(hash_bytes(b"abc"), 0x44bc_2cf5_ad77_0999);
        assert_eq!(
            hash_bytes(b"The quick brown fox jumps over the lazy dog"),
            0x0b24_2d36_1fda_71bc
        );
    }

    #[test]
    fn hashes_plain_numeric_and_signed_zero_bits() {
        assert_eq!(
            hash_bytes(&42i32.to_le_bytes()),
            XxHash64::oneshot(0, &42i32.to_le_bytes())
        );
        assert_eq!(
            hash_bytes(&42i64.to_le_bytes()),
            XxHash64::oneshot(0, &42i64.to_le_bytes())
        );
        // +0.0 and -0.0 have different bit patterns and therefore distinct hashes.
        assert_ne!(
            hash_bytes(&0.0f64.to_le_bytes()),
            hash_bytes(&(-0.0f64).to_le_bytes())
        );
        assert_ne!(
            hash_bytes(&0.0f32.to_le_bytes()),
            hash_bytes(&(-0.0f32).to_le_bytes())
        );
    }
}
