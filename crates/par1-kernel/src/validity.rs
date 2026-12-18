//! Thin convenience re-export facade for bitmap run iteration, compaction, and
//! portable bit extraction.
//!
//! Prefer importing from the canonical homes in new code:
//!
//! - [`Runs`] from [`par1_ir::bit`].
//! - [`prefix_with_values`] and [`valid_runs`] from [`par1_ir::mask`].
//! - [`compact_copy_into`], [`compact_into`], and [`compact_mask_copy_into`]
//!   from [`crate::compact`].
//! - [`pext_u64_portable`] from [`crate::bitops`].

pub use par1_ir::bit::Runs;
pub use par1_ir::mask::{prefix_with_values, valid_runs};

pub use crate::bitops::pext_u64_portable;
pub use crate::compact::{compact_copy_into, compact_into, compact_mask_copy_into};
