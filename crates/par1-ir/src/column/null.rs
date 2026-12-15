//! Construct typed empty and all-null columns.

use std::sync::Arc;

use super::{IrBuf, IrColumn, IrData as C, IrNulls, Offsets, Scalar};
use crate::error::{IrError, Result};
use crate::schema::{IntervalUnit, IrField, IrType as D};

impl IrColumn {
    /// Creates an empty column whose [`IrData`](super::IrData) matches `data_type`.
    pub fn new_empty(data_type: &D) -> Result<Self> {
        Self::new_null(data_type, 0)
    }

    /// Creates `len` null rows whose [`IrData`](super::IrData) matches `data_type`.
    ///
    /// Only nonempty ordinary columns carry a validity bitmap. A dictionary
    /// stores nulls on its keys, and a run-end column encodes nulls in its
    /// values instead of storing per-row validity.
    pub fn new_null(data_type: &D, len: usize) -> Result<Self> {
        let column = null_column(data_type, len)?;
        column.validate_layout(data_type)?;
        Ok(column)
    }
}

fn reserve<T>(vec: &mut Vec<T>, len: usize) -> Result<()> {
    vec.try_reserve_exact(len)
        .map_err(|reason| IrError::allocation(len, reason))
}

fn defaults<T: Scalar + Default>(len: usize) -> Result<IrBuf<T>> {
    let mut values = Vec::new();
    reserve(&mut values, len)?;
    values.resize(len, T::default());
    Ok(IrBuf::from_vec(values))
}

fn offset_count(len: usize) -> Result<usize> {
    len.checked_add(1)
        .ok_or_else(|| IrError::invalid("too many null column offsets"))
}

fn scaled_len(len: usize, width: i32) -> Result<(usize, usize)> {
    let width = usize::try_from(width).map_err(|_| IrError::invalid("negative fixed width"))?;
    let total = width
        .checked_mul(len)
        .ok_or_else(|| IrError::invalid("null column fixed width overflows"))?;
    Ok((width, total))
}

fn list(field: &IrField, len: usize, large: bool, views: bool) -> Result<C> {
    let count = if views { len } else { offset_count(len)? };
    let offsets = |n| {
        if large {
            Ok(Offsets::I64(defaults(n)?))
        } else {
            Ok(Offsets::I32(defaults(n)?))
        }
    };
    Ok(C::List {
        offsets: offsets(count)?,
        sizes: views.then(|| offsets(count)).transpose()?,
        child: Box::new(null_column(field.data_type(), 0)?),
    })
}

fn run_ends(data_type: &D, len: usize) -> Result<IrColumn> {
    macro_rules! end {
        ($variant:ident, $t:ty) => {
            C::$variant(if len == 0 {
                IrBuf::empty()
            } else {
                let end = <$t>::try_from(len).map_err(|_| {
                    IrError::count("terminal null run end", len, <$t>::MAX as usize)
                })?;
                IrBuf::from_vec(vec![end])
            })
        };
    }
    let data = match data_type {
        D::Int16 => end!(Int16, i16),
        D::Int32 => end!(Int32, i32),
        D::Int64 => end!(Int64, i64),
        _ => return Err(IrError::invalid("run ends must be Int16, Int32, or Int64")),
    };
    IrColumn::new(data, 0, usize::from(len > 0), None)
}

fn null_column(data_type: &D, len: usize) -> Result<IrColumn> {
    let data = match data_type {
        D::Null => return IrColumn::new(C::Null, 0, len, None),
        D::Boolean => C::Boolean(defaults(len.div_ceil(8))?),
        D::Int8 => C::Int8(defaults(len)?),
        D::Int16 => C::Int16(defaults(len)?),
        D::Int32
        | D::Date32
        | D::Time32(_)
        | D::Decimal32(..)
        | D::Interval(IntervalUnit::YearMonth) => C::Int32(defaults(len)?),
        D::Int64
        | D::Date64
        | D::Time64(_)
        | D::Timestamp(..)
        | D::Duration(_)
        | D::Decimal64(..) => C::Int64(defaults(len)?),
        D::UInt8 => C::UInt8(defaults(len)?),
        D::UInt16 | D::Float16 => C::UInt16(defaults(len)?),
        D::UInt32 => C::UInt32(defaults(len)?),
        D::UInt64 => C::UInt64(defaults(len)?),
        D::Float32 => C::Float32(defaults(len)?),
        D::Float64 => C::Float64(defaults(len)?),
        D::Decimal128(..) => C::Int128(defaults(len)?),
        D::Decimal256(..) => C::Int256(defaults(len)?),
        D::Interval(IntervalUnit::DayTime) => C::DayTime(defaults(len)?),
        D::Interval(IntervalUnit::MonthDayNano) => C::MonthDayNano(defaults(len)?),
        D::Binary | D::Utf8 => C::Binary {
            offsets: Offsets::I32(defaults(offset_count(len)?)?),
            values: IrBuf::empty(),
        },
        D::LargeBinary | D::LargeUtf8 => C::Binary {
            offsets: Offsets::I64(defaults(offset_count(len)?)?),
            values: IrBuf::empty(),
        },
        D::BinaryView | D::Utf8View => C::View {
            views: defaults(len)?,
            buffers: Vec::new(),
        },
        D::FixedSizeBinary(width) => {
            let (width, bytes) = scaled_len(len, *width)?;
            C::FixedSizeBinary {
                width,
                values: defaults(bytes)?,
            }
        }
        D::Uuid => {
            let (width, bytes) = scaled_len(len, 16)?;
            C::FixedSizeBinary {
                width,
                values: defaults(bytes)?,
            }
        }
        D::Struct(fields) => {
            let mut children = Vec::new();
            reserve(&mut children, fields.len())?;
            for field in fields {
                children.push(null_column(field.data_type(), len)?);
            }
            C::Struct(children)
        }
        D::List(field) | D::Map(field, _) => list(field, len, false, false)?,
        D::LargeList(field) => list(field, len, true, false)?,
        D::ListView(field) => list(field, len, false, true)?,
        D::LargeListView(field) => list(field, len, true, true)?,
        D::FixedSizeList(field, size) => {
            let (size, child_len) = scaled_len(len, *size)?;
            C::FixedSizeList {
                size,
                child: Box::new(null_column(field.data_type(), child_len)?),
            }
        }
        D::Dictionary(key, value) => {
            let data = C::Dictionary {
                keys: Box::new(null_column(key, len)?),
                values: Arc::new(null_column(value, 0)?),
            };
            return IrColumn::new(data, 0, len, None);
        }
        D::RunEndEncoded(end, value) => {
            let data = C::RunEndEncoded {
                run_ends: Box::new(run_ends(end.data_type(), len)?),
                values: Box::new(null_column(value.data_type(), usize::from(len > 0))?),
            };
            return IrColumn::new(data, 0, len, None);
        }
    };
    let nulls = (len > 0)
        .then(|| IrNulls::new(defaults(len.div_ceil(8))?, 0, len, Some(len)))
        .transpose()?;
    IrColumn::new(data, 0, len, nulls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::TimeUnit;

    fn field(ty: D, nullable: bool) -> IrField {
        IrField::new("item", ty, nullable)
    }

    fn map() -> D {
        let fields = vec![
            IrField::new("key", D::Utf8, false),
            IrField::new("value", D::BinaryView, true),
        ];
        D::Map(field(D::Struct(fields), false).into(), false)
    }

    #[test]
    fn builds_empty_and_all_null_columns_of_every_type() {
        use TimeUnit::{Microsecond, Millisecond, Nanosecond, Second};
        for ty in [
            D::Null,
            D::Boolean,
            D::Int8,
            D::Int16,
            D::Int32,
            D::Int64,
            D::UInt8,
            D::UInt16,
            D::UInt32,
            D::UInt64,
            D::Float16,
            D::Float32,
            D::Float64,
            D::Timestamp(Microsecond, Some(Arc::from("UTC"))),
            D::Date32,
            D::Date64,
            D::Time32(Millisecond),
            D::Time64(Nanosecond),
            D::Duration(Second),
            D::Interval(IntervalUnit::YearMonth),
            D::Interval(IntervalUnit::DayTime),
            D::Interval(IntervalUnit::MonthDayNano),
            D::Binary,
            D::FixedSizeBinary(4),
            D::FixedSizeBinary(0),
            D::LargeBinary,
            D::BinaryView,
            D::Utf8,
            D::LargeUtf8,
            D::Utf8View,
            D::List(field(D::Int8, true).into()),
            D::LargeList(field(D::Int8, false).into()),
            D::ListView(field(D::Int8, true).into()),
            D::LargeListView(field(D::Int8, false).into()),
            D::FixedSizeList(field(D::Int8, false).into(), 3),
            D::FixedSizeList(field(D::Int8, false).into(), 0),
            D::Struct(vec![IrField::new("required", D::Boolean, false)]),
            D::Struct(vec![]),
            D::Dictionary(Box::new(D::UInt8), Box::new(D::Utf8)),
            D::Decimal32(9, 1),
            D::Decimal64(18, 2),
            D::Decimal128(38, 4),
            D::Decimal256(76, 8),
            map(),
            D::RunEndEncoded(field(D::Int16, false).into(), field(D::Utf8, true).into()),
        ] {
            let empty = IrColumn::new_empty(&ty).unwrap();
            assert_eq!(empty.len(), 0, "{ty}");
            assert!(empty.nulls().is_none(), "{ty}");
            empty.validate_layout(&ty).unwrap();
            let column = IrColumn::new_null(&ty, 9).unwrap();
            assert_eq!(column.len(), 9, "{ty}");
            column.validate_layout(&ty).unwrap();
            match column.data() {
                C::Null | C::Dictionary { .. } | C::RunEndEncoded { .. } => {
                    assert!(column.nulls().is_none(), "{ty}")
                }
                _ => assert_eq!(column.nulls().unwrap().null_count(), 9, "{ty}"),
            }
        }
    }

    #[test]
    fn builds_null_children_and_zero_offsets() {
        let ty = D::FixedSizeList(
            field(
                D::Struct(vec![IrField::new("required", D::Int32, false)]),
                false,
            )
            .into(),
            2,
        );
        let column = IrColumn::new_null(&ty, 3).unwrap();
        let C::FixedSizeList { child, size } = column.data() else {
            panic!("expected fixed list")
        };
        assert_eq!(*size, 2);
        assert_eq!(child.nulls().unwrap().null_count(), 6);
        let C::Struct(children) = child.data() else {
            panic!("expected struct")
        };
        assert_eq!(children[0].nulls().unwrap().null_count(), 6);

        let column = IrColumn::new_null(&map(), 3).unwrap();
        let C::List {
            offsets: Offsets::I32(offsets),
            sizes: None,
            child,
        } = column.data()
        else {
            panic!("expected map")
        };
        assert_eq!(offsets.as_slice(), &[0, 0, 0, 0]);
        assert!(child.nulls().is_none());
        let C::Struct(children) = child.data() else {
            panic!("expected entries")
        };
        assert_eq!(children.len(), 2);
        assert!(children.iter().all(IrColumn::is_empty));

        let column = IrColumn::new_null(&D::LargeListView(field(D::Int8, true).into()), 3).unwrap();
        let C::List {
            offsets: Offsets::I64(offsets),
            sizes: Some(Offsets::I64(sizes)),
            child,
        } = column.data()
        else {
            panic!("expected large list view")
        };
        assert_eq!(offsets.as_slice(), &[0, 0, 0]);
        assert_eq!(sizes.as_slice(), &[0, 0, 0]);
        assert!(child.is_empty());
    }

    #[test]
    fn encodes_nulls_in_dictionary_keys_and_run_values() {
        let dict = D::Dictionary(Box::new(D::UInt8), Box::new(D::Binary));
        let column = IrColumn::new_null(&dict, 4).unwrap();
        let C::Dictionary { keys, values } = column.data() else {
            panic!("expected dictionary")
        };
        assert_eq!(keys.nulls().unwrap().null_count(), 4);
        assert!(values.is_empty());
        let runs = D::RunEndEncoded(field(D::Int32, false).into(), field(D::Int32, true).into());
        let column = IrColumn::new_null(&runs, 4).unwrap();
        let C::RunEndEncoded { run_ends, values } = column.data() else {
            panic!("expected runs")
        };
        let C::Int32(run_ends) = run_ends.data() else {
            panic!("expected i32 ends")
        };
        assert_eq!(run_ends.as_slice(), &[4]);
        assert_eq!(values.nulls().unwrap().null_count(), 1);
    }

    #[test]
    fn rejects_overflow_and_incompatible_layouts() {
        assert!(IrColumn::new_null(&D::FixedSizeBinary(2), usize::MAX).is_err());
        assert!(IrColumn::new_null(&D::Binary, usize::MAX).is_err());
        assert!(IrColumn::new_null(&D::Float64, usize::MAX).is_err());
        assert!(IrColumn::new_empty(&D::FixedSizeBinary(-1)).is_err());
        assert!(IrColumn::new_empty(&D::FixedSizeList(field(D::Int32, true).into(), -1)).is_err());
        assert!(IrColumn::new_empty(&D::Map(field(D::Int32, false).into(), false)).is_err());
        assert!(
            IrColumn::new_empty(&D::Dictionary(Box::new(D::Boolean), Box::new(D::Int8))).is_err()
        );
        let runs = D::RunEndEncoded(field(D::Int16, false).into(), field(D::Int32, true).into());
        assert!(IrColumn::new_null(&runs, i16::MAX as usize + 1).is_err());
    }
}
