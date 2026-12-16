//! Validity bitmap run iteration and compatibility re-exports.
//!
//! Compaction implementations live in [`crate::compact`].

pub use par1_ir::bit::Runs;
pub use par1_ir::mask::{prefix_with_values, valid_runs};

pub use crate::bitops::pext_u64_portable;
pub use crate::compact::{
    compact_copy_into, compact_copy_width, compact_into, compact_mask_copy_into,
};
