//! The Arrow-free columnar representation that `par1`'s reader and writer
//! share.
//!
//! The crate does not depend on Arrow. Its only dependency is
//! [`par1_format`].
//!
//! - [`bit`]: bit chunks, runs of set bits, and set-bit counts.
//! - [`bitmap`]: a fallible validity bitmap builder with eight scratch bytes
//!   of headroom for 64-bit stores.
//! - [`error`]: [`IrError`], the error of every fallible operation here.

#![doc(test(attr(deny(warnings))))]
pub mod bit;
pub mod bitmap;
pub mod error;

pub use error::{IrError, Result};
