//! Zero-copy borrowed write-input boundary feeding leaf shredding.
//!
//! [`ColumnInput`] isolates write-only input shapes—such as run-end encoding
//! and masked nulls underneath nullable or list ancestors—inside `par1-writer`
//! so callers like `par1-arrow` can shred arrays directly into
//! [`crate::WriteLeaf`] values without building an intermediate `IrBatch`.
//! Splitting [`ColumnInput::bytes`] from [`ColumnInput::pin`] ensures transient
//! parent validity bitmaps and list-view/shifted-list buffers are read directly
//! without taking reference-counted ownership or issuing allocation identities.

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{DictId, RawBuf};
use par1_ir::column::{IrData, Offsets as LegacyOffsets};
use par1_ir::schema::{DictKey, IrType};
use par1_ir::{IrColumn, Mask};

/// Unforgeable witness that a [`ColumnInput`] implementation is backed by a
/// carrier whose content invariants are already enforced at construction time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedToken(());

/// Unforgeable monotonic identity of an immutable validated dictionary table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifiedDictId(DictId);

impl VerifiedDictId {
    #[inline]
    pub(crate) const fn get(self) -> DictId {
        self.0
    }
}

/// Signed integer width of the `run_ends` child of a run-end encoded column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunEndWidth {
    /// 16-bit signed run ends (`i16`).
    I16,
    /// 32-bit signed run ends (`i32`).
    I32,
    /// 64-bit signed run ends (`i64`).
    I64,
}

/// Allocation-free storage classification yielded by [`ColumnInput::kind`].
#[derive(Clone)]
pub enum InputKind<C: ColumnInput> {
    /// Null-typed input with no backing buffers.
    Null,
    /// Packed LSB-first boolean bitmap.
    Bool(C::Buf),
    /// Fixed-width native-endian scalar or opaque fixed byte buffer.
    Fixed {
        /// Width of one element in bytes.
        width: u32,
        /// Base-2 logarithm of required element alignment in bytes.
        align_log2: u8,
        /// Backing byte buffer.
        data: C::Buf,
    },
    /// Variable-width bytes delimited by signed 32-bit offsets.
    Bytes32 {
        /// Backing `i32` offsets buffer.
        offsets: C::Buf,
        /// Backing payload bytes buffer.
        values: C::Buf,
    },
    /// Variable-width bytes delimited by signed 64-bit offsets.
    Bytes64 {
        /// Backing `i64` offsets buffer.
        offsets: C::Buf,
        /// Backing payload bytes buffer.
        values: C::Buf,
    },
    /// 16-byte inline-or-referenced views (out-of-line slabs exposed via
    /// [`ColumnInput::variadic_len`] and [`ColumnInput::variadic_buf`]).
    ByteView {
        /// Backing 16-byte view descriptors buffer.
        views: C::Buf,
    },
    /// Dictionary-encoded column with integer keys and a child values column.
    Dict {
        /// Integer key representation.
        key: DictKey,
        /// Backing key element buffer.
        keys: C::Buf,
        /// Starting element index inside `keys` before the outer column offset.
        keys_offset: usize,
        /// Number of accessible elements inside `keys` starting at `keys_offset`.
        keys_len: usize,
        /// Dictionary values column.
        values: C,
        /// Stable monotonic dictionary identity minted only for immutable validated
        /// dictionaries.
        dict_id: Option<VerifiedDictId>,
    },
    /// Run-end encoded column (writer input only).
    RunEnd {
        /// Signed integer width of `ends`.
        width: RunEndWidth,
        /// Backing run-ends buffer.
        ends: C::Buf,
        /// Starting element index inside `ends`.
        ends_offset: usize,
        /// Number of elements in `ends` starting at `ends_offset`.
        ends_len: usize,
        /// Run values column.
        values: C,
    },
    /// Struct column whose children are retrieved with [`ColumnInput::child`].
    Struct {
        /// Number of direct child columns.
        child_count: usize,
    },
    /// 32-bit offset variable-length list or map column.
    List32 {
        /// Backing `i32` offsets buffer.
        offsets: C::Buf,
        /// Child element (or map entries struct) column.
        child: C,
    },
    /// 64-bit offset variable-length list column.
    List64 {
        /// Backing `i64` offsets buffer.
        offsets: C::Buf,
        /// Child element column.
        child: C,
    },
    /// 32-bit offset-and-size list-view column.
    ListView32 {
        /// Backing `i32` offsets buffer.
        offsets: C::Buf,
        /// Backing `i32` sizes buffer.
        sizes: C::Buf,
        /// Child element column.
        child: C,
    },
    /// 64-bit offset-and-size list-view column.
    ListView64 {
        /// Backing `i64` offsets buffer.
        offsets: C::Buf,
        /// Backing `i64` sizes buffer.
        sizes: C::Buf,
        /// Child element column.
        child: C,
    },
    /// Fixed-size list column.
    FixedList {
        /// Number of child elements per parent entry.
        size: u32,
        /// Flattened element child column.
        child: C,
    },
}

impl<C: ColumnInput> Copy for InputKind<C> {}

/// Read-only borrowed columnar source accepted by the writer's leaf shredder.
///
/// Masked nulls beneath nullable structs or masked-out list elements are
/// permitted here; the shredder evaluates reachability before enforcing
/// non-nullable target schema constraints.
pub trait ColumnInput: Copy {
    /// Mutable adapter context threaded into [`Self::pin`] (e.g. an Arrow
    /// allocation-identity table, or `()` for `par1-ir` columns).
    type Ctx;
    /// Lightweight handle addressing one raw buffer owned by this input.
    type Buf: Copy;

    /// Logical starting element offset within this node's own payload buffers.
    fn offset(&self) -> usize;

    /// Number of logical entries exposed by this node.
    fn len(&self) -> usize;

    /// Whether this node has zero logical entries.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Physical validity mask for `0..self.len()`, or `None` if all rows are
    /// valid. Does not pin the backing buffer.
    fn validity(&self) -> Option<Mask<'_>>;

    /// Underlying validity buffer handle and bit offset of logical row `0`,
    /// queried only when retaining a leaf validity bitmap without copying.
    fn validity_buf(&self) -> Option<(Self::Buf, usize)>;

    /// Optional validity mask carried directly on dictionary `keys` when distinct
    /// from [`Self::validity`].
    #[inline]
    fn keys_validity(&self) -> Option<Mask<'_>> {
        None
    }

    /// Optional validity mask carried on the `run_ends` child of a run-end node.
    #[inline]
    fn ends_validity(&self) -> Option<Mask<'_>> {
        None
    }

    /// Returns a crate-minted [`VerifiedToken`] only when content invariants
    /// (offset monotonicity, view containment, dictionary key ranges, and
    /// matching `bytes()` / `pin()` backing slices) are guaranteed by the
    /// carrier type itself. External implementations inherit the default `None`.
    #[inline]
    fn verified_token(&self) -> Option<VerifiedToken> {
        None
    }

    /// Whether this subtree contains any `ListView` or `LargeListView` node.
    fn has_list_view(&self) -> bool;

    /// Logical [`IrType`] describing a leaf column (used for encoder type matching).
    ///
    /// # Errors
    ///
    /// Returns an error if the source column's logical type cannot be represented.
    fn leaf_type(&self) -> Result<IrType>;

    /// Classifies this node's storage layout without allocating.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed or unsupported container/leaf storage.
    fn kind(&self) -> Result<InputKind<Self>>;

    /// Returns direct child `index` of a [`InputKind::Struct`] node.
    fn child(&self, index: usize) -> Self;

    /// Number of variadic out-of-line data slabs for [`InputKind::ByteView`].
    #[inline]
    fn variadic_len(&self) -> usize {
        0
    }

    /// Returns variadic out-of-line slab `index` for [`InputKind::ByteView`].
    fn variadic_buf(&self, index: usize) -> Self::Buf;

    /// Borrows the raw backing bytes of `buf` for transient validation or level
    /// calculation without taking shared ownership or looking up an `AllocId`.
    fn bytes(&self, buf: Self::Buf) -> &[u8];

    /// Pins `buf` as an immutable [`RawBuf`] retained by a [`crate::WriteLeaf`]
    /// until its open Parquet page is flushed.
    ///
    /// # Errors
    ///
    /// Returns an error if the external buffer coordinates are invalid.
    fn pin(&self, buf: Self::Buf, ctx: &mut Self::Ctx) -> Result<RawBuf>;
}

// ---------------------------------------------------------------------------
// Borrowed `&IrColumn` adapter paired with its schema `IrType`
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct LegacyColumn<'a> {
    pub(crate) col: &'a IrColumn,
    pub(crate) ty: &'a IrType,
}

impl<'a> ColumnInput for LegacyColumn<'a> {
    type Ctx = ();
    type Buf = &'a RawBuf;

    #[inline]
    fn offset(&self) -> usize {
        self.col.offset()
    }

    #[inline]
    fn len(&self) -> usize {
        self.col.len()
    }

    #[inline]
    fn validity(&self) -> Option<Mask<'_>> {
        self.col.nulls().map(par1_ir::IrNulls::mask)
    }

    #[inline]
    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.col
            .nulls()
            .map(|n| (n.bits().as_raw(), n.mask().offset()))
    }

    #[inline]
    fn keys_validity(&self) -> Option<Mask<'_>> {
        match self.col.data() {
            IrData::Dictionary { keys, .. } => keys.nulls().map(par1_ir::IrNulls::mask),
            _ => None,
        }
    }

    #[inline]
    fn ends_validity(&self) -> Option<Mask<'_>> {
        match self.col.data() {
            IrData::RunEndEncoded { run_ends, .. } => run_ends.nulls().map(par1_ir::IrNulls::mask),
            _ => None,
        }
    }

    fn has_list_view(&self) -> bool {
        crate::leaf::has_list_view(self.ty)
    }

    fn leaf_type(&self) -> Result<IrType> {
        Ok(self.ty.clone())
    }

    fn kind(&self) -> Result<InputKind<Self>> {
        let fixed = |_ty: &IrType, data: &'a RawBuf, width: u32, align_log2: u8| InputKind::Fixed {
            width,
            align_log2,
            data,
        };
        Ok(match self.col.data() {
            IrData::Null => InputKind::Null,
            IrData::Boolean(b) => InputKind::Bool(b.as_raw()),
            IrData::Int8(b) => fixed(self.ty, b.as_raw(), 1, 0),
            IrData::UInt8(b) => fixed(self.ty, b.as_raw(), 1, 0),
            IrData::Int16(b) => fixed(self.ty, b.as_raw(), 2, 1),
            IrData::UInt16(b) => fixed(self.ty, b.as_raw(), 2, 1),
            IrData::Int32(b) => fixed(self.ty, b.as_raw(), 4, 2),
            IrData::UInt32(b) => fixed(self.ty, b.as_raw(), 4, 2),
            IrData::Float32(b) => fixed(self.ty, b.as_raw(), 4, 2),
            IrData::Int64(b) => fixed(self.ty, b.as_raw(), 8, 3),
            IrData::UInt64(b) => fixed(self.ty, b.as_raw(), 8, 3),
            IrData::Float64(b) => fixed(self.ty, b.as_raw(), 8, 3),
            IrData::DayTime(b) => fixed(self.ty, b.as_raw(), 8, 2),
            IrData::MonthDayNano(b) => fixed(
                self.ty,
                b.as_raw(),
                16,
                align_of::<par1_ir::column::MonthDayNano>().trailing_zeros() as u8,
            ),
            IrData::Int128(b) => fixed(
                self.ty,
                b.as_raw(),
                16,
                align_of::<i128>().trailing_zeros() as u8,
            ),
            IrData::Int256(b) => fixed(
                self.ty,
                b.as_raw(),
                32,
                align_of::<par1_ir::column::Int256>().trailing_zeros() as u8,
            ),
            IrData::FixedSizeBinary { width, values } => InputKind::Fixed {
                width: u32::try_from(*width).map_err(|_| {
                    ParquetError::invalid_input("fixed-size binary width exceeds u32")
                })?,
                align_log2: 0,
                data: values.as_raw(),
            },
            IrData::Binary {
                offsets: LegacyOffsets::I32(o),
                values,
            } => InputKind::Bytes32 {
                offsets: o.as_raw(),
                values: values.as_raw(),
            },
            IrData::Binary {
                offsets: LegacyOffsets::I64(o),
                values,
            } => InputKind::Bytes64 {
                offsets: o.as_raw(),
                values: values.as_raw(),
            },
            IrData::View { views, .. } => InputKind::ByteView {
                views: views.as_raw(),
            },
            IrData::Dictionary { keys, values } => {
                let (key, raw) = match keys.data() {
                    IrData::Int8(b) => (DictKey::I8, b.as_raw()),
                    IrData::Int16(b) => (DictKey::I16, b.as_raw()),
                    IrData::Int32(b) => (DictKey::I32, b.as_raw()),
                    IrData::Int64(b) => (DictKey::I64, b.as_raw()),
                    IrData::UInt8(b) => (DictKey::U8, b.as_raw()),
                    IrData::UInt16(b) => (DictKey::U16, b.as_raw()),
                    IrData::UInt32(b) => (DictKey::U32, b.as_raw()),
                    IrData::UInt64(b) => (DictKey::U64, b.as_raw()),
                    _ => {
                        return Err(ParquetError::invalid_input(
                            "dictionary keys must be integers",
                        ));
                    }
                };
                let IrType::Dictionary(_, val_ty) = self.ty else {
                    return Err(ParquetError::invalid_input("expected Dictionary type"));
                };
                InputKind::Dict {
                    key,
                    keys: raw,
                    keys_offset: keys.offset(),
                    keys_len: keys.len(),
                    values: LegacyColumn {
                        col: values,
                        ty: val_ty,
                    },
                    dict_id: None,
                }
            }
            IrData::RunEndEncoded { run_ends, values } => {
                let (width, raw) = match run_ends.data() {
                    IrData::Int16(b) => (RunEndWidth::I16, b.as_raw()),
                    IrData::Int32(b) => (RunEndWidth::I32, b.as_raw()),
                    IrData::Int64(b) => (RunEndWidth::I64, b.as_raw()),
                    _ => {
                        return Err(ParquetError::invalid_input(
                            "run ends must be signed i16/i32/i64",
                        ));
                    }
                };
                let IrType::RunEndEncoded(_, val_field) = self.ty else {
                    return Err(ParquetError::invalid_input("expected RunEndEncoded type"));
                };
                InputKind::RunEnd {
                    width,
                    ends: raw,
                    ends_offset: run_ends.offset(),
                    ends_len: run_ends.len(),
                    values: LegacyColumn {
                        col: values,
                        ty: val_field.data_type(),
                    },
                }
            }
            IrData::Struct(children) => InputKind::Struct {
                child_count: children.len(),
            },
            IrData::List {
                offsets,
                sizes,
                child,
            } => {
                let child_ty = match self.ty {
                    IrType::Map(entries, _) => entries.data_type(),
                    other => other
                        .list_element()
                        .ok_or_else(|| ParquetError::invalid_input("expected list field type"))?
                        .data_type(),
                };
                let child = LegacyColumn {
                    col: child,
                    ty: child_ty,
                };
                match (offsets, sizes) {
                    (LegacyOffsets::I32(o), None) => InputKind::List32 {
                        offsets: o.as_raw(),
                        child,
                    },
                    (LegacyOffsets::I64(o), None) => InputKind::List64 {
                        offsets: o.as_raw(),
                        child,
                    },
                    (LegacyOffsets::I32(o), Some(LegacyOffsets::I32(s))) => InputKind::ListView32 {
                        offsets: o.as_raw(),
                        sizes: s.as_raw(),
                        child,
                    },
                    (LegacyOffsets::I64(o), Some(LegacyOffsets::I64(s))) => InputKind::ListView64 {
                        offsets: o.as_raw(),
                        sizes: s.as_raw(),
                        child,
                    },
                    _ => {
                        return Err(ParquetError::invalid_input(
                            "mismatched list offset and size widths",
                        ));
                    }
                }
            }
            IrData::FixedSizeList { size, child } => {
                let child_ty = self
                    .ty
                    .list_element()
                    .ok_or_else(|| {
                        ParquetError::invalid_input("expected fixed-size list field type")
                    })?
                    .data_type();
                InputKind::FixedList {
                    size: u32::try_from(*size).map_err(|_| {
                        ParquetError::invalid_input("fixed-size list size exceeds u32")
                    })?,
                    child: LegacyColumn {
                        col: child,
                        ty: child_ty,
                    },
                }
            }
        })
    }

    fn child(&self, index: usize) -> Self {
        let (IrData::Struct(children), IrType::Struct(fields)) = (self.col.data(), self.ty) else {
            panic!("child() called on non-struct LegacyColumn");
        };
        Self {
            col: &children[index],
            ty: fields[index].data_type(),
        }
    }

    fn variadic_len(&self) -> usize {
        match self.col.data() {
            IrData::View { buffers, .. } => buffers.len(),
            _ => 0,
        }
    }

    fn variadic_buf(&self, index: usize) -> Self::Buf {
        let IrData::View { buffers, .. } = self.col.data() else {
            panic!("variadic_buf() called on non-View LegacyColumn");
        };
        buffers[index].as_raw()
    }

    #[inline]
    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        buf.as_bytes()
    }

    #[inline]
    fn pin(&self, buf: Self::Buf, _ctx: &mut Self::Ctx) -> Result<RawBuf> {
        Ok(buf.clone())
    }
}
