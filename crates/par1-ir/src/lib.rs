//! The Arrow-free columnar representation that `par1`'s reader and writer
//! share.
//!
//! The crate does not depend on Arrow. Its only dependency is
//! [`par1_format`].
//!
//! - [`bit`]: arbitrary windows of packed bits.
//! - [`error`]: [`IrError`], the error of every fallible operation here.

#![doc(test(attr(deny(warnings))))]
pub mod bit;
pub mod error;

pub use error::{IrError, Result};
