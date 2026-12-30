//! Native columnar intermediate representation shared by `par1`'s reader,
//! writer, row codecs, and external adapters.
//!
//! Data moves through schemas, columns, and batches:
//!
//! 1. Schemas ([`schema`]): [`IrSchema`] holds an ordered list of [`IrField`]
//!    entries, each pairing a name, nullability, metadata, and logical
//!    [`IrType`]. [`schema::read`] maps Parquet schemas into read-side
//!    assembly trees, and [`schema::ir_to_parquet_schema`] lowers an
//!    [`IrSchema`] back to a Parquet schema.
//! 2. Columns ([`column`](mod@column), [`scalar`], [`values`], [`offset`]): each field is
//!    backed by an owned [`IrColumn`] pairing a self-windowed [`IrData`]
//!    payload with an optional [`Validity`] null bitmap. Fixed-width leaves
//!    use padding-free [`Scalar`] and [`Pod`] types (including
//!    [`scalar::Int256`], [`scalar::DayTime`], and [`scalar::MonthDayNano`]).
//!    Variable-width leaves use [`BinaryValues`], [`Utf8Values`],
//!    [`BinaryViews`], [`Utf8Views`], or [`Dictionary`], while nested lists
//!    and maps use [`Offsets`] and [`ListViewRanges`].
//! 3. Batches ([`batch`]): [`IrBatch`] pairs a shared `Arc<IrSchema>` with one
//!    [`IrColumn`] per field and validates schema conformance, row counts,
//!    nullability, and nesting depth in [`IrBatch::try_new`].
//!
//! Slicing an [`IrBatch`], [`IrColumn`], or buffer is O(1) and shares backing
//! memory without copying. Underlying [`RawBuf`] and typed [`IrBuf`] handles
//! defer reference counting until cloned or sliced, so uniquely owned buffers
//! from dropped batches can be reclaimed into a [`BufPool`] (or per-column
//! [`ColumnPool`]) via [`InitBuf`].
//!
//! Row-level bitmasks split ownership from borrowing across [`mask`],
//! [`bitmap`], [`validity`], and [`bit`]: [`BitSlice`] is a `Copy` borrowed
//! view with a sound cached [`BitCount`], [`BitBuf`] owns an immutable bit
//! window built by [`BitBuilder`], and [`Validity`] wraps a non-empty
//! [`BitBuf`] that normalizes all-valid columns to `None`.
//!
//! Column-filter types ([`ColumnPredicate`], [`ValuePredicate`],
//! [`ColumnSelector`], [`ScalarValue`], and [`col`]) live in [`pred`] so row
//! codecs and the reader share one filter representation.
//!
//! Runtime dependencies are limited to [`par1_format`] and [`bytes`]. External
//! adapters such as `par1-arrow` sit above this crate and share its buffers
//! without copying.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use par1_ir::{
//!     IrBatch, IrBuf, IrColumn, IrField, IrSchema, IrType, RawBuf, Validity,
//! };
//!
//! let schema = Arc::new(IrSchema::new(vec![
//!     IrField::new("id", IrType::Int32, false),
//!     IrField::new("score", IrType::Float64, true),
//! ]));
//! let ids = IrColumn::from_typed(
//!     &IrType::Int32,
//!     IrBuf::from_vec(vec![10_i32, 20, 30]),
//!     0,
//!     3,
//!     None,
//! )?;
//! let validity = Validity::try_new(RawBuf::from_vec(vec![0b101_u8]), 0, 3)?;
//! let scores = IrColumn::from_typed(
//!     &IrType::Float64,
//!     IrBuf::from_vec(vec![1.5_f64, 0.0, 3.5]),
//!     0,
//!     3,
//!     validity,
//! )?;
//!
//! let batch = IrBatch::try_new(schema, vec![ids, scores], 3)?;
//! let tail = batch.slice(1, 2)?;
//! assert_eq!(tail.num_rows(), 2);
//! assert_eq!(
//!     tail.column(0).unwrap().as_scalar_slice::<i32>(),
//!     Some([20, 30].as_slice()),
//! );
//! assert!(!tail.column(1).unwrap().is_valid(0));
//! assert!(tail.column(1).unwrap().is_valid(1));
//! # Ok::<(), par1_ir::IrError>(())
//! ```

#![deny(unsafe_code)]
#![doc(test(attr(deny(warnings))))]

pub mod batch;
pub mod bit;
pub mod bitmap;
pub mod buffer;
pub mod column;
pub mod error;
pub mod geospatial;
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
pub use geospatial::{GeospatialKind, GeospatialRef, GeospatialType};
pub use mask::BitSlice;
pub use offset::{ListViewRanges, Offset, OffsetSlice, Offsets};
pub use pred::{
    ColumnPredicate, ColumnSelector, ColumnStep, FilterExpr, ScalarValue, ValuePredicate, col,
    row_group_index, row_number,
};
pub use scalar::{Pod, Scalar};
pub use schema::{BinaryLayout, DictKey, FieldMatching, IrField, IrMap, IrSchema, IrType};
pub use validity::Validity;
pub use values::{BinaryValues, BinaryViews, Utf8Values, Utf8Views};
