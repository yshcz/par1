//! The Arrow-free columnar representation that `par1`'s reader and writer
//! share.
//!
//! The crate does not depend on Arrow. Its normal dependencies are
//! [`par1_format`] and [`bytes`].
//!
//! - [`batch`]: a schema and the columns of a run of rows.
//! - [`bit`]: bit chunks, runs of set bits, and set-bit counts.
//! - [`bitmap`]: a fallible validity bitmap builder with eight scratch bytes
//!   of headroom for 64-bit stores.
//! - [`buffer`]: refcounted byte buffers with a stable allocation identity.
//! - [`mod@column`]: the columns of a batch, including nested ones.
//! - [`error`]: [`IrError`], the error of every fallible operation here.
//! - [`mask`]: a borrowed validity window with an optional known count.
//! - [`offset`]: the sealed `i32` / `i64` offset trait.
//! - [`schema`]: Arrow-free field and data types and the Parquet-to-field
//!   tree a decoder follows.

#![doc(test(attr(deny(warnings))))]
pub mod batch;
pub mod bit;
pub mod bitmap;
pub mod buffer;
pub mod column;
pub mod error;
pub mod mask;
pub mod offset;
pub mod schema;

pub use batch::IrBatch;
pub use column::{IrColumn, IrNulls};
pub use error::{IrError, Result};
pub use mask::Mask;
pub use offset::Offset;
