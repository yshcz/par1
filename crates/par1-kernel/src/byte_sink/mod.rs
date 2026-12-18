//! Invariant-preserving byte-array and byte-view accumulators for building
//! `par1-ir` string and binary leaves.
//!
//! - [`OffsetSink`], [`OffsetBatch`], and [`DictOffsetSink`] accumulate
//!   contiguous offset-based buffers (`Utf8`, `Binary`, `LargeUtf8`,
//!   `LargeBinary`), maintaining monotonic offsets and optional UTF-8 validity
//!   with atomic rollback on error or unwind.
//! - [`ViewSink`], [`ViewBatch`], and [`DictViewSink`] accumulate 16-byte
//!   byte views (`Utf8View`, `BinaryView`) over zero-copy page/dictionary slots
//!   and pooled open arenas ([`ArenaPool`], [`SlabOps`]), with slot compaction
//!   via [`compact_views`].
//! - [`PlainChunkFrames`], [`FramedPlainChunk`], [`Utf8PlainChunk`], and
//!   [`PlainSliceRun`] frame 4-byte length-prefixed `PLAIN` byte arrays in
//!   L1-sized chunks with masked SIMD UTF-8 validation.

mod dict;
mod errors;
mod offsets;
mod plain_frame;
mod staged_utf8;
#[cfg(test)]
mod tests;
mod views;

pub use dict::{OffsetDictionary, ViewDictionary};
pub use errors::{
    BoundSliceSpec, ByteInput, CompactAction, OffsetLeaf, SliceRef, ViewLeaf,
    check_emitted_view_offsets, inline_view_slice, invalid_utf8, outline_view_slice,
    packed_overflow, too_many_view_buffers, view_offset_overflow,
};
pub use offsets::{DictOffsetSink, OffsetBatch, OffsetSink};
pub use plain_frame::{
    FrameEof, FramedPlainChunk, PLAIN_CHUNK_CAP, PlainChunkCursor, PlainChunkFrames, PlainFrame,
    PlainSliceRun, Utf8PlainChunk, frame_plain_slice_run, plain_eof_error, try_read_frame,
};
pub use staged_utf8::StagedUtf8;
pub use views::{
    ArenaPool, ArenaRelease, DictViewSink, SlabDrop, SlabOps, ViewBatch, ViewSink, compact_views,
    seal_packed_with_pool, with_pool_slabs,
};

pub(crate) use errors::{built_view_overflow, starts_at_boundaries};
pub(crate) use offsets::{
    ByteOut, DictByteOut, DictOutOp, FixedWidthDictSink, PlainOutOp, append_inline,
    append_prefixed, append_two,
};
pub(crate) use plain_frame::{
    check_plain_count, check_truncated_plain_utf8, decode_plain_views_cursor, equal_lengths,
    inline_blocks, long_blocks, view_from_plain, view_from_plain_u32,
};
