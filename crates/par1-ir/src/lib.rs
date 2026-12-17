//! Native columnar intermediate representation shared by `par1`'s reader,
//! writer, row codecs, and adapters.
//!
//! - **Schemas** ([`schema`]): [`IrSchema`], [`IrField`], and [`IrType`]
//!   describe logical column types and Parquet-to-batch field mappings.
//! - **Data** ([`batch`], [`column`](mod@column), [`values`], [`offset`]): [`IrBatch`]
//!   pairs a shared schema with owned [`IrColumn`] trees backed by typed
//!   payloads (`BinaryValues`, `Utf8Values`, `BinaryViews`, `Utf8Views`,
//!   `Dictionary`) and indexing buffers (`Offsets`, `ListViewRanges`).
//!   Structural and content invariants are checked on construction via
//!   `try_new`.
//! - **Buffers** ([`buffer`]): [`RawBuf`] and [`IrBuf`] hold immutable
//!   contiguous memory with deferred reference counting, alongside [`InitBuf`],
//!   [`BufPool`], and [`ColumnPool`] for aligned buffer reuse.
//! - **Bitmasks** ([`mask`], [`bitmap`], [`validity`], [`bit`]):
//!   - [`BitSlice`] borrows a row-level bit window (validity or filter
//!     selection) independently of ownership with a sound cached [`BitCount`].
//!   - [`BitBuf`] owns an immutable packed bit window (such as a filter
//!     result), constructed with [`BitBuilder`].
//!   - [`Validity`] wraps a non-empty [`BitBuf`] for column null bitmaps,
//!     normalized to `None` when a column has no nulls.
//!   - [`bit`] holds low-level word-chunk, run iterators, and
//!     [`bit::BitWordWriter`].
//!
//! Runtime dependencies are limited to [`par1_format`] and [`bytes`]. External
//! adapters such as `par1-arrow` sit above this crate and share its buffers
//! without copying.

#![deny(unsafe_code)]
#![doc(test(attr(deny(warnings))))]

pub mod batch;
pub mod bit;
pub mod bitmap;
pub mod buffer;
pub mod column;
pub mod error;
pub mod mask;
pub mod offset;
pub mod pred;
pub mod scalar;
pub mod schema;
#[doc(hidden)]
pub mod sort;
pub mod validity;
pub mod values;

pub use batch::IrBatch;
pub use bit::BitCount;
pub use bitmap::{BitBuf, BitBuilder};
pub use buffer::{BufOwner, BufPool, ColumnPool, DictId, InitBuf, IrBuf, RawBuf};
pub use column::{DictKeys, DictKeysRef, Dictionary, IrColumn, IrData, SharedDict};
pub use error::{IrError, IrErrorKind, Result};
pub use mask::BitSlice;
pub use offset::{ListViewRanges, Offset, Offsets};
pub use scalar::Pod;
pub use schema::{DictKey, IrField, IrMap, IrSchema, IrType};
pub use validity::Validity;
pub use values::{BinaryValues, BinaryViews, Utf8Values, Utf8Views};
