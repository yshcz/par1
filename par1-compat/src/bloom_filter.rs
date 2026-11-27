//! Split block bloom filters of `par1_format::bloom_filter` and
//! `parquet::bloom_filter`.
//!
//! Both keep the same blocks; a conversion copies the bitset once through a
//! buffer of its size.

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::Result;
use parquet::bloom_filter as pq;

use crate::errors::error_from_parquet;

/// Converts a bloom filter to `parquet`'s.
pub fn bloom_filter_to_parquet(filter: &Sbbf) -> Result<pq::Sbbf> {
    let mut bitset = Vec::with_capacity(filter.num_blocks() * 32);
    filter.write_bitset(&mut bitset)?;
    Ok(pq::Sbbf::new(&bitset))
}

/// Converts a bloom filter from `parquet`'s. Fails if its size is not one a
/// native filter can have (a multiple of 32 bytes from
/// [`BITSET_MIN_LENGTH`] to [`BITSET_MAX_LENGTH`]), which `parquet` does not
/// check when it reads a filter.
///
/// [`BITSET_MIN_LENGTH`]: par1_format::bloom_filter::BITSET_MIN_LENGTH
/// [`BITSET_MAX_LENGTH`]: par1_format::bloom_filter::BITSET_MAX_LENGTH
pub fn bloom_filter_from_parquet(filter: &pq::Sbbf) -> Result<Sbbf> {
    let mut bitset = Vec::with_capacity(filter.num_blocks() * 32);
    filter
        .write_bitset(&mut bitset)
        .map_err(error_from_parquet)?;
    Sbbf::from_bitset(&bitset)
}
