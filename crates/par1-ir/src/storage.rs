//! Share immutable column buffers without copying their contents.

use std::alloc::Layout;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::buffer::{BufferOwner, SharedBuffer};
use crate::column::{ColumnData, IrColumn, IrNulls, Offsets, Scalar, Values};
use crate::error::{IrError, Result};

/// Type-erased owner for a `Vec<T>` allocation transferred into a [`SharedBuffer`].
struct OwnedBytes {
    ptr: NonNull<u8>,
    len_bytes: usize,
    cap_bytes: usize,
    align: usize,
}

// SAFETY: `OwnedBytes` owns an immutable byte allocation originally owned by a
// `Vec<T>` of `T: Scalar` (which is `Send + Sync + Copy` with no padding).
unsafe impl Send for OwnedBytes {}
// SAFETY: `OwnedBytes` only exposes shared immutable `&[u8]` references.
unsafe impl Sync for OwnedBytes {}

impl Drop for OwnedBytes {
    fn drop(&mut self) {
        if self.cap_bytes != 0 {
            // SAFETY: `ptr` was allocated by the global allocator via `Vec<T>`
            // with `Layout::array::<T>(cap)` which equals `(cap_bytes, align)`.
            let layout = unsafe { Layout::from_size_align_unchecked(self.cap_bytes, self.align) };
            // SAFETY: unique ownership of the allocation in `Arc::drop`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl BufferOwner for OwnedBytes {
    fn bytes(&self) -> &[u8] {
        // SAFETY: `len_bytes` initialized bytes reside at `ptr` (or `len_bytes == 0`
        // with a non-null aligned dangling pointer).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len_bytes) }
    }

    fn allocation_size(&self) -> usize {
        self.cap_bytes
    }
}

#[inline(never)]
fn share_owned_bytes(
    ptr: NonNull<u8>,
    len_bytes: usize,
    cap_bytes: usize,
    align: usize,
) -> SharedBuffer {
    SharedBuffer::new(Arc::new(OwnedBytes {
        ptr,
        len_bytes,
        cap_bytes,
        align,
    }))
}

#[inline(never)]
fn share_pinned_bytes(column: &Arc<IrColumn>, bytes: &[u8], capacity: usize) -> SharedBuffer {
    SharedBuffer::new(Arc::new(PinnedValues {
        _column: Arc::clone(column),
        bytes: NonNull::from(bytes),
        capacity,
    }))
}

/// A byte view of owned scalars inside an immutable, retained column.
struct PinnedValues {
    _column: Arc<IrColumn>,
    bytes: NonNull<[u8]>,
    capacity: usize,
}

// SAFETY: The immutable slice belongs to the retained, thread-safe column.
unsafe impl Send for PinnedValues {}
// SAFETY: The memory cannot be changed while the owner retains the column.
unsafe impl Sync for PinnedValues {}

impl BufferOwner for PinnedValues {
    fn bytes(&self) -> &[u8] {
        // SAFETY: share_from only pins buffers that descend from this owner.
        // Its Arc keeps the vector and all initialized bytes alive.
        unsafe { self.bytes.as_ref() }
    }

    fn allocation_size(&self) -> usize {
        self.capacity
    }
}

impl<T: Scalar> Values<T> {
    /// Makes the backing allocation shareable, without copying any values.
    #[must_use]
    pub fn into_shared(self) -> Self {
        const { assert!(size_of::<T>() > 0) };
        match self {
            Self::Owned(values) => {
                let mut values = ManuallyDrop::new(values);
                let len_bytes = values.len() * size_of::<T>();
                let cap_bytes = values.capacity() * size_of::<T>();
                let ptr = NonNull::new(values.as_mut_ptr().cast::<u8>())
                    .unwrap_or_else(NonNull::dangling);
                Self::Shared(share_owned_bytes(
                    ptr,
                    len_bytes,
                    cap_bytes,
                    align_of::<T>(),
                ))
            }
            shared @ Self::Shared(_) => shared,
        }
    }

    fn share_from(&self, owner: Option<&Arc<IrColumn>>) -> Result<Self> {
        match (self, owner) {
            (Self::Owned(values), Some(column)) => Ok(Self::Shared(share_pinned_bytes(
                column,
                T::as_bytes(values),
                values.capacity() * size_of::<T>(),
            ))),
            _ => self.clone_shared(),
        }
    }
}

impl<T> Values<T> {
    /// Shares the backing allocation. Returns an error for owned storage.
    pub fn clone_shared(&self) -> Result<Self> {
        match self {
            Self::Shared(values) => Ok(Self::Shared(values.clone())),
            Self::Owned(_) => Err(IrError::invalid("cannot clone unshared values")),
        }
    }
}

impl Offsets {
    fn into_shared(self) -> Self {
        match self {
            Self::I32(v) => Self::I32(v.into_shared()),
            Self::I64(v) => Self::I64(v.into_shared()),
        }
    }

    fn share_from(&self, owner: Option<&Arc<IrColumn>>) -> Result<Self> {
        Ok(match self {
            Self::I32(v) => Self::I32(v.share_from(owner)?),
            Self::I64(v) => Self::I64(v.share_from(owner)?),
        })
    }
}

impl IrColumn {
    /// Shares this column's buffers, keeping the original column alive when
    /// a buffer is still owned. Never copies buffer contents.
    #[must_use]
    pub fn clone_pinned(self: &Arc<Self>) -> Self {
        share_column(self, Some(self)).expect("pinning keeps all column buffers alive")
    }
}

// A supplied owner is always the column itself or an ancestor in its tree.
fn share_column(column: &IrColumn, owner: Option<&Arc<IrColumn>>) -> Result<IrColumn> {
    if owner.is_none() {
        return column.clone_shared();
    }
    let nulls = column
        .nulls()
        .map(|n| -> Result<_> {
            let mask = n.mask();
            IrNulls::new(
                n.bits().share_from(owner)?,
                mask.offset(),
                mask.len(),
                mask.known_valid_count().map(|count| mask.len() - count),
            )
        })
        .transpose()?;
    IrColumn::new(
        column.data().share_from(owner)?,
        column.offset(),
        column.len(),
        nulls,
    )
}

fn ensure_shared(values: Arc<IrColumn>) -> Arc<IrColumn> {
    if buffers_are_shared(&values) {
        return values;
    }
    Arc::new(match Arc::try_unwrap(values) {
        Ok(values) => values.into_shared(),
        Err(values) => values.clone_pinned(),
    })
}

fn buffers_are_shared(column: &IrColumn) -> bool {
    column
        .nulls()
        .is_none_or(|n| matches!(n.bits(), Values::Shared(_)))
        && column.data().buffers_are_shared()
}

impl ColumnData {
    pub(super) fn into_shared(self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Boolean(v) => Self::Boolean(v.into_shared()),
            Self::Int8(v) => Self::Int8(v.into_shared()),
            Self::Int16(v) => Self::Int16(v.into_shared()),
            Self::Int32(v) => Self::Int32(v.into_shared()),
            Self::Int64(v) => Self::Int64(v.into_shared()),
            Self::UInt8(v) => Self::UInt8(v.into_shared()),
            Self::UInt16(v) => Self::UInt16(v.into_shared()),
            Self::UInt32(v) => Self::UInt32(v.into_shared()),
            Self::UInt64(v) => Self::UInt64(v.into_shared()),
            Self::Float16(v) => Self::Float16(v.into_shared()),
            Self::Float32(v) => Self::Float32(v.into_shared()),
            Self::Float64(v) => Self::Float64(v.into_shared()),
            Self::Decimal128(v) => Self::Decimal128(v.into_shared()),
            Self::Decimal256(v) => Self::Decimal256(v.into_shared()),
            Self::YearMonth(v) => Self::YearMonth(v.into_shared()),
            Self::DayTime(v) => Self::DayTime(v.into_shared()),
            Self::MonthDayNano(v) => Self::MonthDayNano(v.into_shared()),
            Self::Binary { offsets, values } => Self::Binary {
                offsets: offsets.into_shared(),
                values: values.into_shared(),
            },
            Self::FixedSizeBinary { width, values } => Self::FixedSizeBinary {
                width,
                values: values.into_shared(),
            },
            Self::View { views, buffers } => Self::View {
                views: views.into_shared(),
                buffers: buffers.into_iter().map(Values::into_shared).collect(),
            },
            Self::List {
                offsets,
                sizes,
                child,
            } => Self::List {
                offsets: offsets.into_shared(),
                sizes: sizes.map(Offsets::into_shared),
                child: Box::new(child.into_shared()),
            },
            Self::FixedSizeList { size, child } => Self::FixedSizeList {
                size,
                child: Box::new(child.into_shared()),
            },
            Self::Struct(children) => {
                Self::Struct(children.into_iter().map(IrColumn::into_shared).collect())
            }
            Self::Dictionary { keys, values } => Self::Dictionary {
                keys: Box::new(keys.into_shared()),
                values: ensure_shared(values),
            },
            Self::RunEndEncoded { run_ends, values } => Self::RunEndEncoded {
                run_ends: Box::new(run_ends.into_shared()),
                values: Box::new(values.into_shared()),
            },
        }
    }

    pub(super) fn clone_shared(&self) -> Result<Self> {
        self.share_from(None)
    }

    fn share_from(&self, owner: Option<&Arc<IrColumn>>) -> Result<Self> {
        let child = |column: &IrColumn| share_column(column, owner).map(Box::new);
        Ok(match self {
            Self::Null => Self::Null,
            Self::Boolean(v) => Self::Boolean(v.share_from(owner)?),
            Self::Int8(v) => Self::Int8(v.share_from(owner)?),
            Self::Int16(v) => Self::Int16(v.share_from(owner)?),
            Self::Int32(v) => Self::Int32(v.share_from(owner)?),
            Self::Int64(v) => Self::Int64(v.share_from(owner)?),
            Self::UInt8(v) => Self::UInt8(v.share_from(owner)?),
            Self::UInt16(v) => Self::UInt16(v.share_from(owner)?),
            Self::UInt32(v) => Self::UInt32(v.share_from(owner)?),
            Self::UInt64(v) => Self::UInt64(v.share_from(owner)?),
            Self::Float16(v) => Self::Float16(v.share_from(owner)?),
            Self::Float32(v) => Self::Float32(v.share_from(owner)?),
            Self::Float64(v) => Self::Float64(v.share_from(owner)?),
            Self::Decimal128(v) => Self::Decimal128(v.share_from(owner)?),
            Self::Decimal256(v) => Self::Decimal256(v.share_from(owner)?),
            Self::YearMonth(v) => Self::YearMonth(v.share_from(owner)?),
            Self::DayTime(v) => Self::DayTime(v.share_from(owner)?),
            Self::MonthDayNano(v) => Self::MonthDayNano(v.share_from(owner)?),
            Self::Binary { offsets, values } => Self::Binary {
                offsets: offsets.share_from(owner)?,
                values: values.share_from(owner)?,
            },
            Self::FixedSizeBinary { width, values } => Self::FixedSizeBinary {
                width: *width,
                values: values.share_from(owner)?,
            },
            Self::View { views, buffers } => Self::View {
                views: views.share_from(owner)?,
                buffers: buffers
                    .iter()
                    .map(|b| b.share_from(owner))
                    .collect::<Result<_>>()?,
            },
            Self::List {
                offsets,
                sizes,
                child: values,
            } => Self::List {
                offsets: offsets.share_from(owner)?,
                sizes: sizes.as_ref().map(|s| s.share_from(owner)).transpose()?,
                child: child(values)?,
            },
            Self::FixedSizeList {
                size,
                child: values,
            } => Self::FixedSizeList {
                size: *size,
                child: child(values)?,
            },
            Self::Struct(children) => Self::Struct(
                children
                    .iter()
                    .map(|c| share_column(c, owner))
                    .collect::<Result<_>>()?,
            ),
            Self::Dictionary { keys, values } => Self::Dictionary {
                keys: child(keys)?,
                values: if buffers_are_shared(values) {
                    Arc::clone(values)
                } else if owner.is_some() {
                    Arc::new(values.clone_pinned())
                } else {
                    return Err(IrError::invalid("cannot clone unshared dictionary values"));
                },
            },
            Self::RunEndEncoded { run_ends, values } => Self::RunEndEncoded {
                run_ends: child(run_ends)?,
                values: child(values)?,
            },
        })
    }

    fn buffers_are_shared(&self) -> bool {
        macro_rules! shared {
            ($($v:expr),+) => { $(matches!($v, Values::Shared(_)))&&+ };
        }
        let offsets_shared = |o: &Offsets| match o {
            Offsets::I32(v) => shared!(v),
            Offsets::I64(v) => shared!(v),
        };
        match self {
            Self::Null => true,
            Self::Boolean(v) | Self::UInt8(v) | Self::FixedSizeBinary { values: v, .. } => {
                shared!(v)
            }
            Self::Int8(v) => shared!(v),
            Self::Int16(v) => shared!(v),
            Self::Int32(v) | Self::YearMonth(v) => shared!(v),
            Self::Int64(v) => shared!(v),
            Self::UInt16(v) | Self::Float16(v) => shared!(v),
            Self::UInt32(v) => shared!(v),
            Self::UInt64(v) => shared!(v),
            Self::Float32(v) => shared!(v),
            Self::Float64(v) => shared!(v),
            Self::Decimal128(v) => shared!(v),
            Self::Decimal256(v) => shared!(v),
            Self::DayTime(v) => shared!(v),
            Self::MonthDayNano(v) => shared!(v),
            Self::Binary { offsets, values } => offsets_shared(offsets) && shared!(values),
            Self::View { views, buffers } => shared!(views) && buffers.iter().all(|b| shared!(b)),
            Self::List {
                offsets,
                sizes,
                child,
            } => {
                offsets_shared(offsets)
                    && sizes.as_ref().is_none_or(offsets_shared)
                    && buffers_are_shared(child)
            }
            Self::FixedSizeList { child, .. } => buffers_are_shared(child),
            Self::Struct(children) => children.iter().all(buffers_are_shared),
            Self::Dictionary { keys, values } => {
                buffers_are_shared(keys) && buffers_are_shared(values)
            }
            Self::RunEndEncoded { run_ends, values } => {
                buffers_are_shared(run_ends) && buffers_are_shared(values)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IrNulls;

    #[test]
    fn sharing_retains_value_and_bitmap_allocations() {
        let mut values = Vec::with_capacity(32);
        values.extend([9i32, 10, 20, 30, 40, 50]);
        let values_ptr = values.as_ptr();
        let values_capacity = values.capacity();
        let mut bits = Vec::with_capacity(16);
        bits.push(0b0010_1010);
        let bits_ptr = bits.as_ptr();
        let bits_capacity = bits.capacity();
        let nulls = IrNulls::new(Values::Owned(bits), 1, 5, Some(2)).unwrap();
        let column = IrColumn::new(ColumnData::Int32(Values::Owned(values)), 1, 5, Some(nulls))
            .unwrap()
            .into_shared();
        let front = column.clone_shared().unwrap().slice(0, 2).unwrap();
        let tail = column.slice(2, 3).unwrap().into_shared();
        let mut identities = Vec::new();
        for (column, start, expected) in [
            (front, 1, vec![Some(10), None]),
            (tail, 3, vec![Some(30), None, Some(50)]),
        ] {
            let ColumnData::Int32(Values::Shared(values)) = column.data() else {
                panic!("expected shared integer storage");
            };
            let nulls = column.nulls().unwrap();
            let Values::Shared(bits) = nulls.bits() else {
                panic!("expected shared validity storage");
            };
            identities.push((values.alloc_id(), bits.alloc_id()));
            assert_eq!(values.allocation_size(), values_capacity * size_of::<i32>());
            assert_eq!(bits.allocation_size(), bits_capacity);
            assert_eq!(values.bytes().as_ptr(), values_ptr.cast());
            assert_eq!(bits.bytes().as_ptr(), bits_ptr);
            assert_eq!(column.offset(), start);
            assert_eq!(nulls.mask().offset(), start);
            let ColumnData::Int32(values) = column.data() else {
                unreachable!();
            };
            let actual: Vec<_> = values.as_slice().unwrap()[start..start + column.len()]
                .iter()
                .enumerate()
                .map(|(i, &v)| nulls.mask().is_valid(i).then_some(v))
                .collect();
            assert_eq!(actual, expected);
        }
        assert_eq!(identities[0], identities[1]);
    }

    #[test]
    fn shared_dictionary_keeps_its_value_column_identity() {
        let values = IrColumn::new(ColumnData::Int32(Values::Owned(vec![42])), 0, 1, None).unwrap();
        let values = Arc::new(values.into_shared());
        let keys = IrColumn::new(ColumnData::UInt8(Values::Owned(vec![0, 0])), 0, 2, None).unwrap();
        let dict = IrColumn::new(
            ColumnData::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            0,
            2,
            None,
        )
        .unwrap()
        .into_shared();
        let sliced = dict.clone_shared().unwrap().slice(1, 1).unwrap();
        let ColumnData::Dictionary {
            values: selected, ..
        } = sliced.data()
        else {
            panic!("expected dictionary storage");
        };
        assert!(Arc::ptr_eq(&values, selected));
    }

    #[test]
    fn pinning_keeps_owned_descendants_and_validity_alive() {
        let data = vec![42i32, 0];
        let bits = vec![0b01];
        let data_ptr = data.as_ptr();
        let bits_ptr = bits.as_ptr();
        let nulls = IrNulls::new(Values::Owned(bits), 0, 2, Some(1)).unwrap();
        let child =
            IrColumn::new(ColumnData::Int32(Values::Owned(data)), 0, 2, Some(nulls)).unwrap();
        let column = Arc::new(IrColumn::new(ColumnData::Struct(vec![child]), 0, 2, None).unwrap());
        let pinned = column.clone_pinned();
        drop(column);
        let ColumnData::Struct(children) = pinned.data() else {
            panic!("expected struct storage");
        };
        let ColumnData::Int32(data) = children[0].data() else {
            panic!("expected integer storage");
        };
        assert_eq!(data.as_slice().unwrap().as_ptr(), data_ptr);
        assert_eq!(data.as_slice().unwrap(), &[42, 0]);
        assert_eq!(
            children[0].nulls().unwrap().mask().bytes().as_ptr(),
            bits_ptr
        );
        assert_eq!(children[0].nulls().unwrap().null_count(), 1);
        assert!(pinned.clone_shared().is_ok());
    }

    #[test]
    fn shared_clone_rejects_owned_descendants_and_validity() {
        let column = IrColumn::new(ColumnData::Int32(Values::Owned(vec![42])), 0, 1, None).unwrap();
        assert!(column.clone_shared().is_err());
        let parent = IrColumn::new(ColumnData::Struct(vec![column]), 0, 1, None).unwrap();
        assert!(parent.clone_shared().is_err());
        assert!(parent.into_shared().clone_shared().is_ok());
        let nulls = IrNulls::new(Values::Owned(vec![0]), 0, 1, Some(1)).unwrap();
        let data = ColumnData::Boolean(Values::Shared(SharedBuffer::from_vec(vec![0])));
        let column = IrColumn::new(data, 0, 1, Some(nulls)).unwrap();
        assert!(column.clone_shared().is_err());
        assert!(column.into_shared().clone_shared().is_ok());
    }
}
