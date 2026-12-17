//! Sealed output-buffer and streaming-window primitives for page decompression.
//!
//! This leaf subsystem owns output-buffer initialization tracking and ownership
//! across one-shot and streaming decompression:
//!
//! - [`Dst`]: whole-page output slice tracking an initialized prefix high-water
//!   mark (`buf[..init]`), together with closed `Vec` / [`SegmentBuf`](crate::SegmentBuf)
//!   projection helpers (`write_vec_uninit`, `write_segment_uninit`).
//! - `MatchWindow` and `SlackWindow`: LZ77 output windows enforcing that
//!   `buf[..written]` is strictly initialized across literal writes,
//!   overlapping back-reference copies, and margin-checked wild-copy loops.
//! - [`StreamWindow`], `ZstdCtx`, and `ZstdStreamBuf`: exclusive
//!   [`SegmentBuf`](crate::SegmentBuf) ownership for resumable streaming
//!   decompression, enforcing pointer and `DCtx` stability for
//!   `ZSTD_d_stableOutBuffer` and high-water-mark recovery on failure or
//!   unwind.

mod dst;
#[cfg(feature = "lz4")]
mod lz4_slack;
#[cfg(any(feature = "snap", feature = "lz4"))]
mod match_window;
mod stream;

pub(super) use dst::{Dst, write_segment_uninit, write_vec_uninit};
#[cfg(feature = "lz4")]
pub(super) use lz4_slack::SlackWindow;
#[cfg(any(feature = "snap", feature = "lz4"))]
pub(super) use match_window::{MatchCursor, MatchWindow};
pub(super) use stream::StreamWindow;
#[cfg(feature = "zstd")]
pub(super) use stream::{ZstdCtx, ZstdStreamBuf};
