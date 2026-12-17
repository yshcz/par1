//! Dictionary encoding, decoding, and key-matching kernels.
//!
//! Split cleanly between the write path and the read path:
//!
//! - **Write-side interning**: [`fixed`] ([`FixedDictionary`]), [`wide`]
//!   ([`WideTable`]), [`bytes`] ([`ByteDictionary`]), and [`hash`] map values
//!   to compact dictionary keys while building a column chunk's dictionary
//!   page.
//! - **Read-side value resolution**: [`gather`] resolves RLE/bit-packed index
//!   streams against a decoded dictionary into flat primitive, offset, or view
//!   buffers.
//! - **Read-side key & filter fast paths**: [`keys`] extracts normalized
//!   dictionary key arrays directly when the output stays dictionary-encoded,
//!   and [`filter`] matches predicates directly on dictionary index streams
//!   without materializing rejected values.

pub mod bytes;
pub mod filter;
pub mod fixed;
pub mod gather;
pub mod hash;
mod hints;
pub mod keys;
pub mod wide;

pub use bytes::ByteDictionary;
pub use filter::{
    DictKeyPred, match_bitpacked_keys, match_bitpacked_keys_selected, match_dict_runs_all,
    match_dict_runs_selected, match_keys_bitset64, match_keys_bitset64_words,
};
pub use fixed::{Bits, FixedDictionary, FixedValue};
pub use wide::WideTable;
