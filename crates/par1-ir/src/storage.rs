//! Share immutable column buffers without copying their contents.

use std::sync::Arc;

use crate::buffer::{BufferOwner, SharedBuffer};
use crate::column::{ColumnData, IrColumn, Offsets, Scalar, Values};
use crate::error::{IrError, Result};

struct ScalarOwner<T>(Vec<T>);

impl<T: Scalar> BufferOwner for ScalarOwner<T> {
    fn bytes(&self) -> &[u8] {
        T::as_bytes(&self.0)
    }

    fn allocation_size(&self) -> usize {
        self.0.capacity() * size_of::<T>()
    }
}

impl<T: Scalar> Values<T> {
    /// Makes the backing allocation shareable, without copying any values.
    #[must_use]
    pub fn into_shared(self) -> Self {
        match self {
            Self::Owned(values) => Self::Shared(SharedBuffer::new(Arc::new(ScalarOwner(values)))),
            shared @ Self::Shared(_) => shared,
        }
    }
}

impl<T> Values<T> {
    /// Shares the backing allocation. Returns an error for owned storage.
    pub fn clone_shared(&self) -> Result<Self> {
        match self {
            Self::Shared(values) => Ok(Self::Shared(values.clone())),
            Self::Owned(_) => Err(IrError::Invalid("cannot clone unshared values")),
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

    fn clone_shared(&self) -> Result<Self> {
        Ok(match self {
            Self::I32(v) => Self::I32(v.clone_shared()?),
            Self::I64(v) => Self::I64(v.clone_shared()?),
        })
    }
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
                values: Box::new(values.into_shared()),
            },
            Self::RunEndEncoded { run_ends, values } => Self::RunEndEncoded {
                run_ends: Box::new(run_ends.into_shared()),
                values: Box::new(values.into_shared()),
            },
        }
    }

    pub(super) fn clone_shared(&self) -> Result<Self> {
        Ok(match self {
            Self::Null => Self::Null,
            Self::Boolean(v) => Self::Boolean(v.clone_shared()?),
            Self::Int8(v) => Self::Int8(v.clone_shared()?),
            Self::Int16(v) => Self::Int16(v.clone_shared()?),
            Self::Int32(v) => Self::Int32(v.clone_shared()?),
            Self::Int64(v) => Self::Int64(v.clone_shared()?),
            Self::UInt8(v) => Self::UInt8(v.clone_shared()?),
            Self::UInt16(v) => Self::UInt16(v.clone_shared()?),
            Self::UInt32(v) => Self::UInt32(v.clone_shared()?),
            Self::UInt64(v) => Self::UInt64(v.clone_shared()?),
            Self::Float16(v) => Self::Float16(v.clone_shared()?),
            Self::Float32(v) => Self::Float32(v.clone_shared()?),
            Self::Float64(v) => Self::Float64(v.clone_shared()?),
            Self::Decimal128(v) => Self::Decimal128(v.clone_shared()?),
            Self::Decimal256(v) => Self::Decimal256(v.clone_shared()?),
            Self::YearMonth(v) => Self::YearMonth(v.clone_shared()?),
            Self::DayTime(v) => Self::DayTime(v.clone_shared()?),
            Self::MonthDayNano(v) => Self::MonthDayNano(v.clone_shared()?),
            Self::Binary { offsets, values } => Self::Binary {
                offsets: offsets.clone_shared()?,
                values: values.clone_shared()?,
            },
            Self::FixedSizeBinary { width, values } => Self::FixedSizeBinary {
                width: *width,
                values: values.clone_shared()?,
            },
            Self::View { views, buffers } => Self::View {
                views: views.clone_shared()?,
                buffers: buffers
                    .iter()
                    .map(Values::clone_shared)
                    .collect::<Result<_>>()?,
            },
            Self::List {
                offsets,
                sizes,
                child,
            } => Self::List {
                offsets: offsets.clone_shared()?,
                sizes: sizes.as_ref().map(Offsets::clone_shared).transpose()?,
                child: Box::new(child.clone_shared()?),
            },
            Self::FixedSizeList { size, child } => Self::FixedSizeList {
                size: *size,
                child: Box::new(child.clone_shared()?),
            },
            Self::Struct(children) => Self::Struct(
                children
                    .iter()
                    .map(IrColumn::clone_shared)
                    .collect::<Result<_>>()?,
            ),
            Self::Dictionary { keys, values } => Self::Dictionary {
                keys: Box::new(keys.clone_shared()?),
                values: Box::new(values.clone_shared()?),
            },
            Self::RunEndEncoded { run_ends, values } => Self::RunEndEncoded {
                run_ends: Box::new(run_ends.clone_shared()?),
                values: Box::new(values.clone_shared()?),
            },
        })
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
