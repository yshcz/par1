//! The Arrow-free columnar representation that `par1`'s reader and writer
//! share.
//!
//! Validity bitmaps, offsets, buffers, levels, and columns describe a batch
//! independently of any array library. Owned and shared buffer layouts let
//! adapters exchange data without copying it. The crate has no `arrow-*`
//! dependency in any feature combination, and its normal dependencies are
//! only [`par1_format`] and [`bytes`].
//!
//! - [`bit`]: bit chunks, runs of set bits, and set-bit counts.
//! - [`bitmap`]: owned packed bitmaps and a fallible builder with eight
//!   scratch bytes of headroom for 64-bit stores.
//! - [`mask`]: a borrowed validity window with an optional known count.
//! - [`offset`]: the sealed `i32` / `i64` offset trait.
//! - [`buffer`]: immutable buffers that defer reference counting until shared.
//! - [`schema`]: Arrow-free field and data types and the Parquet-to-field
//!   tree a decoder follows.
//! - [`levels`]: definition and repetition levels of nested columns.
//! - [`mod@column`]: the columns of a batch, including nested ones.
//! - [`batch`]: a schema and the columns of a run of rows.
//! - [`error`]: [`IrError`], the error of every fallible operation here.
//!
//! # Copying
//!
//! [`IrBuf`] holds plain `Vec<T>` allocations inline with no control block or
//! atomic operations until a column is cloned, sliced, retyped, or queried for
//! an [`AllocId`](buffer::AllocId). Cloning is always O(1) without copying
//! payloads. When a batch reaches `arrow-buffer` with sole ownership,
//! [`IrBuf::try_into_vec`] hands the `Vec<T>` straight to
//! `arrow_buffer::Buffer::from_vec`. External writer buffers enter behind
//! [`BufOwner`] and keep their
//! [`AllocId`](buffer::AllocId) across slices so copies are avoided.

#![doc(test(attr(deny(warnings))))]

pub mod batch;
pub mod bit;
pub mod bitmap;
pub mod buffer;
pub mod column;
pub mod error;
pub mod levels;
pub mod mask;
pub mod offset;
pub mod schema;
#[doc(hidden)]
pub mod sort;
pub mod validity;

pub use batch::IrBatch;
pub use bitmap::Bitmap;
pub use buffer::{BufOwner, BufPool, DictId, IrBuf, MutRawBuf, RawBuf};
pub use column::{IrColumn, IrData, IrNulls};
pub use error::{IrError, IrErrorKind, Result};
pub use mask::Mask;
pub use offset::Offset;
pub use schema::{DictKey, IrField, IrSchema, IrType};
pub use validity::Validity;
