//! Zero-copy borrowed write-input boundary feeding leaf shredding.
//!
//! [`ColumnInput`] lets [`shred_column`](crate::shred_column) and
//! [`WriteLeaf::try_from_input`](crate::WriteLeaf::try_from_input) read
//! columnar data directly into normalized [`WriteLeaf`](crate::WriteLeaf)
//! values without constructing an intermediate [`IrBatch`](par1_ir::IrBatch):
//!
//! - Use [`IrColumnInput`] to wrap an existing [`IrColumn`] and its schema
//!   [`IrType`] when shredding native IR columns (for example, before feeding
//!   parallel [`ColumnEncoder`](crate::ColumnEncoder) instances).
//! - Implement [`ColumnInput`] directly when adapting external columnar memory
//!   such as Arrow arrays. This boundary isolates write-only shapes, including
//!   run-end encoded columns ([`InputKind::RunEnd`]) and masked nulls beneath
//!   nullable structs or lists, inside `par1-writer`.
//!
//! Splitting [`ColumnInput::bytes`] from [`ColumnInput::to_raw_buf`] keeps
//! transient parent validity bitmaps and list offsets borrowed during level
//! calculation, retaining shared [`RawBuf`] ownership only for leaf buffers
//! stored inside a [`WriteLeaf`](crate::WriteLeaf).

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::RawBuf;
use par1_ir::schema::{DictKey, IrMap, IrType};
use par1_ir::{BitSlice, IrColumn, IrData};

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
    fn validity(&self) -> Option<BitSlice<'_>>;

    /// Underlying validity buffer handle and bit offset of logical row `0`,
    /// queried only when retaining a leaf validity bitmap without copying.
    fn validity_buf(&self) -> Option<(Self::Buf, usize)>;

    /// Optional validity mask carried on the `run_ends` child of a run-end node.
    #[inline]
    fn ends_validity(&self) -> Option<BitSlice<'_>> {
        None
    }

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

    /// Borrows the raw backing bytes of `buf` for transient checking or level
    /// calculation without taking shared ownership.
    fn bytes(&self, buf: Self::Buf) -> &[u8];

    /// Shares `buf` as an owned, immutable [`RawBuf`] so a [`crate::WriteLeaf`]
    /// can outlive the borrowed input while an encoder page stays open.
    fn to_raw_buf(&self, buf: Self::Buf) -> RawBuf;
}

#[derive(Clone, Copy)]
enum SchemaNode<'a> {
    Type(&'a IrType),
    MapEntries(&'a IrMap),
}

/// Borrowed [`ColumnInput`] pairing a validated [`IrColumn`] with its logical
/// schema [`IrType`].
#[derive(Clone, Copy)]
pub struct IrColumnInput<'a> {
    col: &'a IrColumn,
    node: SchemaNode<'a>,
}

impl<'a> IrColumnInput<'a> {
    /// Wraps `col` together with its matching schema type `ty`.
    #[inline]
    #[must_use]
    pub const fn new(col: &'a IrColumn, ty: &'a IrType) -> Self {
        Self {
            col,
            node: SchemaNode::Type(ty),
        }
    }
}

impl<'a> ColumnInput for IrColumnInput<'a> {
    type Buf = &'a RawBuf;

    #[inline]
    fn offset(&self) -> usize {
        match self.col.data() {
            IrData::Binary(leaf) => leaf.offsets().offset(),
            IrData::LargeBinary(leaf) => leaf.offsets().offset(),
            IrData::Utf8(leaf) => leaf.offsets().offset(),
            IrData::LargeUtf8(leaf) => leaf.offsets().offset(),
            IrData::BinaryView(leaf) => leaf.offset(),
            IrData::Utf8View(leaf) => leaf.offset(),
            IrData::Dict(leaf) => leaf.offset(),
            IrData::List { offsets, .. } => offsets.offset(),
            IrData::LargeList { offsets, .. } => offsets.offset(),
            IrData::ListView { ranges, .. } => ranges.offset(),
            IrData::LargeListView { ranges, .. } => ranges.offset(),
            _ => self.col.offset(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.col.len()
    }

    #[inline]
    fn validity(&self) -> Option<BitSlice<'_>> {
        self.col.mask()
    }

    #[inline]
    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.col.validity().map(|v| (v.bits(), v.bit_offset()))
    }

    fn leaf_type(&self) -> Result<IrType> {
        match self.node {
            SchemaNode::Type(ty) => Ok(ty.clone()),
            SchemaNode::MapEntries(map) => Ok(map.entries_field().data_type().clone()),
        }
    }

    fn kind(&self) -> Result<InputKind<Self>> {
        let data = self.col.data();
        if !data.is_container()
            && !matches!(data, IrData::Dict(_))
            && !matches!(self.node, SchemaNode::Type(ty) if data.matches_leaf_type(ty))
        {
            return Err(ParquetError::invalid_input(
                "column storage does not match schema type",
            ));
        }
        Ok(match data {
            IrData::Null => InputKind::Null,
            IrData::Boolean { values: b, .. } => InputKind::Bool(b.as_raw()),
            IrData::Fixed {
                width,
                align_log2,
                values,
                ..
            } => InputKind::Fixed {
                width: *width,
                align_log2: *align_log2,
                data: values,
            },
            IrData::Binary(leaf) => InputKind::Bytes32 {
                offsets: leaf.offsets().buffer().as_raw(),
                values: leaf.values(),
            },
            IrData::Utf8(leaf) => InputKind::Bytes32 {
                offsets: leaf.offsets().buffer().as_raw(),
                values: leaf.values(),
            },
            IrData::LargeBinary(leaf) => InputKind::Bytes64 {
                offsets: leaf.offsets().buffer().as_raw(),
                values: leaf.values(),
            },
            IrData::LargeUtf8(leaf) => InputKind::Bytes64 {
                offsets: leaf.offsets().buffer().as_raw(),
                values: leaf.values(),
            },
            IrData::BinaryView(leaf) => InputKind::ByteView {
                views: leaf.views_buffer().as_raw(),
            },
            IrData::Utf8View(leaf) => InputKind::ByteView {
                views: leaf.views_buffer().as_raw(),
            },
            IrData::Dict(leaf) => {
                let SchemaNode::Type(IrType::Dict { key, value, .. }) = self.node else {
                    return Err(ParquetError::invalid_input("expected Dict schema type"));
                };
                if leaf.key_type() != *key {
                    return Err(ParquetError::invalid_input(
                        "dictionary key width does not match schema",
                    ));
                }
                InputKind::Dict {
                    key: *key,
                    keys: leaf.keys().as_raw(),
                    keys_offset: 0,
                    keys_len: leaf.offset() + leaf.len(),
                    values: Self::new(leaf.values().values(), value),
                }
            }
            IrData::Struct {
                fields: children, ..
            } => {
                let expected_len = match self.node {
                    SchemaNode::Type(IrType::Struct(fields)) => fields.len(),
                    SchemaNode::MapEntries(_) => 2,
                    SchemaNode::Type(_) => {
                        return Err(ParquetError::invalid_input("expected Struct schema type"));
                    }
                };
                if children.len() != expected_len {
                    return Err(ParquetError::invalid_input(
                        "struct child count does not match schema",
                    ));
                }
                InputKind::Struct {
                    child_count: children.len(),
                }
            }
            IrData::List { offsets, child } => {
                let child_node = match self.node {
                    SchemaNode::Type(IrType::List(f)) => SchemaNode::Type(f.data_type()),
                    SchemaNode::Type(IrType::Map(map)) => SchemaNode::MapEntries(map),
                    _ => return Err(ParquetError::invalid_input("expected List or Map type")),
                };
                InputKind::List32 {
                    offsets: offsets.buffer().as_raw(),
                    child: Self {
                        col: child,
                        node: child_node,
                    },
                }
            }
            IrData::LargeList { offsets, child } => {
                let SchemaNode::Type(IrType::LargeList(f)) = self.node else {
                    return Err(ParquetError::invalid_input("expected LargeList type"));
                };
                InputKind::List64 {
                    offsets: offsets.buffer().as_raw(),
                    child: Self::new(child, f.data_type()),
                }
            }
            IrData::ListView { ranges, child } => {
                let SchemaNode::Type(IrType::ListView(f)) = self.node else {
                    return Err(ParquetError::invalid_input("expected ListView type"));
                };
                InputKind::ListView32 {
                    offsets: ranges.offsets_buffer().as_raw(),
                    sizes: ranges.sizes_buffer().as_raw(),
                    child: Self::new(child, f.data_type()),
                }
            }
            IrData::LargeListView { ranges, child } => {
                let SchemaNode::Type(IrType::LargeListView(f)) = self.node else {
                    return Err(ParquetError::invalid_input("expected LargeListView type"));
                };
                InputKind::ListView64 {
                    offsets: ranges.offsets_buffer().as_raw(),
                    sizes: ranges.sizes_buffer().as_raw(),
                    child: Self::new(child, f.data_type()),
                }
            }
            IrData::FixedSizeList { size, child, .. } => {
                let SchemaNode::Type(IrType::FixedSizeList(f, expected)) = self.node else {
                    return Err(ParquetError::invalid_input("expected FixedSizeList type"));
                };
                if size != expected {
                    return Err(ParquetError::invalid_input(
                        "fixed-size list length does not match schema",
                    ));
                }
                InputKind::FixedList {
                    size: *size,
                    child: Self::new(child, f.data_type()),
                }
            }
        })
    }

    fn child(&self, index: usize) -> Self {
        let IrData::Struct {
            fields: children, ..
        } = self.col.data()
        else {
            panic!("child() called on non-struct IrColumnInput");
        };
        let ty = match self.node {
            SchemaNode::Type(IrType::Struct(fields)) => fields[index].data_type(),
            SchemaNode::MapEntries(map) => match index {
                0 => map.key.data_type(),
                1 => map.value.data_type(),
                _ => panic!("map entry child index out of range"),
            },
            SchemaNode::Type(_) => panic!("child() called on non-struct schema node"),
        };
        Self::new(&children[index], ty)
    }

    fn variadic_len(&self) -> usize {
        match self.col.data() {
            IrData::BinaryView(leaf) => leaf.buffers().len(),
            IrData::Utf8View(leaf) => leaf.buffers().len(),
            _ => 0,
        }
    }

    fn variadic_buf(&self, index: usize) -> Self::Buf {
        match self.col.data() {
            IrData::BinaryView(leaf) => &leaf.buffers()[index],
            IrData::Utf8View(leaf) => &leaf.buffers()[index],
            _ => panic!("variadic_buf() called on non-view IrColumnInput"),
        }
    }

    #[inline]
    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        buf.as_bytes()
    }

    #[inline]
    fn to_raw_buf(&self, buf: Self::Buf) -> RawBuf {
        buf.clone()
    }
}
