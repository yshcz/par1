use crate::bit::bytes_for_bits;
use crate::buffer::{IrBuf, RawBuf};
use crate::column::{IrColumn, IrData};
use crate::error::{IrError, Result};
use crate::offset::Offset;
use crate::offset::{ListViewRanges, Offsets};
use crate::schema::{DictKey, IrType, MAX_TYPE_DEPTH, fixed_layout_of};
use crate::validity::Validity;
use crate::values::{
    BinaryValues, BinaryViews, DictKeys, Dictionary, SharedDict, Utf8Values, Utf8Views,
};

fn alloc_zero_raw(bytes: usize) -> Result<RawBuf> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(bytes)
        .map_err(|_| IrError::count("all-null buffer bytes", bytes, isize::MAX as usize))?;
    vec.resize(bytes, 0_u8);
    Ok(RawBuf::from_vec(vec))
}

fn alloc_zero_typed<T: crate::column::Scalar + Default>(len: usize) -> Result<IrBuf<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| IrError::count("all-null elements", len, isize::MAX as usize))?;
    vec.resize(len, T::default());
    Ok(IrBuf::from_vec(vec))
}

fn zero_offsets<O: Offset + crate::column::Scalar>(len: usize) -> Result<Offsets<O>> {
    let count = len
        .checked_add(1)
        .ok_or_else(|| IrError::count("all-null offsets", len, usize::MAX - 1))?;
    let buf = alloc_zero_typed::<O>(count)?;
    // SAFETY: `buf` has length `len + 1` and every entry is `O::ZERO`.
    Ok(unsafe { Offsets::new_unchecked(buf, 0, len) })
}

fn zero_list_view_ranges<O: Offset + crate::column::Scalar>(
    len: usize,
) -> Result<ListViewRanges<O>> {
    let offsets = alloc_zero_typed::<O>(len)?;
    let sizes = alloc_zero_typed::<O>(len)?;
    // SAFETY: every `(offset, size)` pair is `(0, 0)`, valid for any `child_len >= 0`.
    Ok(unsafe { ListViewRanges::new_unchecked(offsets, sizes, 0, len, 0) })
}

fn zero_dict_keys(key: DictKey, len: usize) -> Result<DictKeys> {
    Ok(match key {
        DictKey::I8 => DictKeys::I8(alloc_zero_typed(len)?),
        DictKey::I16 => DictKeys::I16(alloc_zero_typed(len)?),
        DictKey::I32 => DictKeys::I32(alloc_zero_typed(len)?),
        DictKey::I64 => DictKeys::I64(alloc_zero_typed(len)?),
        DictKey::U8 => DictKeys::U8(alloc_zero_typed(len)?),
        DictKey::U16 => DictKeys::U16(alloc_zero_typed(len)?),
        DictKey::U32 => DictKeys::U32(alloc_zero_typed(len)?),
        DictKey::U64 => DictKeys::U64(alloc_zero_typed(len)?),
    })
}

fn build_fixed_zero(ty: &IrType, len: usize, nullable: bool) -> Result<IrColumn> {
    let (width, _) = fixed_layout_of(ty).ok_or_else(|| IrError::invalid("expected fixed type"))?;
    let width =
        usize::try_from(width).map_err(|_| IrError::count("all-null width", len, usize::MAX))?;
    let validity = if nullable {
        Validity::all_null(len)?
    } else {
        None
    };
    let data = match ty {
        IrType::Int8 => IrData::Int8(alloc_zero_typed(len)?),
        IrType::UInt8 => IrData::UInt8(alloc_zero_typed(len)?),
        IrType::Int16 => IrData::Int16(alloc_zero_typed(len)?),
        IrType::UInt16 | IrType::Float16 => IrData::UInt16(alloc_zero_typed(len)?),
        IrType::Int32
        | IrType::Date32
        | IrType::Time32(_)
        | IrType::Decimal32(_, _)
        | IrType::Interval(crate::schema::IntervalUnit::YearMonth) => {
            IrData::Int32(alloc_zero_typed(len)?)
        }
        IrType::UInt32 => IrData::UInt32(alloc_zero_typed(len)?),
        IrType::Float32 => IrData::Float32(alloc_zero_typed(len)?),
        IrType::Int64
        | IrType::Date64
        | IrType::Time64(_)
        | IrType::Timestamp(_, _)
        | IrType::Duration(_)
        | IrType::Decimal64(_, _) => IrData::Int64(alloc_zero_typed(len)?),
        IrType::UInt64 => IrData::UInt64(alloc_zero_typed(len)?),
        IrType::Float64 => IrData::Float64(alloc_zero_typed(len)?),
        IrType::Decimal128(_, _) => IrData::Int128(alloc_zero_typed(len)?),
        IrType::Decimal256(_, _) => IrData::Int256(alloc_zero_typed(len)?),
        IrType::Interval(crate::schema::IntervalUnit::DayTime) => {
            IrData::DayTime(alloc_zero_typed(len)?)
        }
        IrType::Interval(crate::schema::IntervalUnit::MonthDayNano) => {
            IrData::MonthDayNano(alloc_zero_typed(len)?)
        }
        IrType::Uuid | IrType::FixedSizeBinary(_) => {
            let bytes = len
                .checked_mul(width)
                .ok_or_else(|| IrError::count("all-null bytes", len, usize::MAX))?;
            IrData::FixedSizeBinary {
                width: width as u32,
                values: alloc_zero_raw(bytes)?,
            }
        }
        _ => unreachable!("checked fixed_layout_of above"),
    };
    IrColumn::try_new(data, 0, len, validity)
}

impl IrColumn {
    /// Builds an empty (zero-row) column matching `data_type`.
    ///
    /// # Errors
    ///
    /// Returns an error if `data_type` exceeds [`MAX_TYPE_DEPTH`].
    pub fn empty_for_type(data_type: &IrType) -> Result<Self> {
        Self::all_null(data_type, 0)
    }

    /// Builds an all-null column of `len` rows matching `data_type`,
    /// iteratively bounded by [`MAX_TYPE_DEPTH`]. See [`Self::filled_zeros`]
    /// to construct placeholder zeroed values without a root null bitmap.
    ///
    /// # Errors
    ///
    /// Returns an error if `data_type` exceeds [`MAX_TYPE_DEPTH`], row-scaled
    /// buffer counts overflow `usize`, or memory reservation fails.
    pub fn all_null(data_type: &IrType, len: usize) -> Result<Self> {
        Self::filled_zeros(data_type, len, true)
    }

    /// Builds a column of `len` zero-initialized entries matching `data_type`.
    /// When `all_null` is `true`, the root carries an all-null validity bitmap;
    /// when `false`, validity is omitted at the root (and non-empty
    /// dictionaries synthesize a single valid zero-filled placeholder entry),
    /// while nested child fields continue to follow their declared nullability.
    ///
    /// # Errors
    ///
    /// Returns an error if `data_type` exceeds [`MAX_TYPE_DEPTH`], counts
    /// overflow `usize`, or allocation fails.
    pub fn filled_zeros(data_type: &IrType, len: usize, all_null: bool) -> Result<Self> {
        enum Step<'a> {
            Enter {
                ty: &'a IrType,
                len: usize,
                nullable: bool,
                depth: usize,
            },
            List {
                len: usize,
                nullable: bool,
            },
            LargeList {
                len: usize,
                nullable: bool,
            },
            ListView {
                len: usize,
                nullable: bool,
            },
            LargeListView {
                len: usize,
                nullable: bool,
            },
            FixedSizeList {
                size: u32,
                len: usize,
                nullable: bool,
            },
            Struct {
                count: usize,
                len: usize,
                nullable: bool,
            },
            Dict {
                key: DictKey,
                len: usize,
                nullable: bool,
            },
        }

        let validity_for = |n: usize, nullable: bool| -> Result<Option<Validity>> {
            if nullable {
                Validity::all_null(n)
            } else {
                Ok(None)
            }
        };

        let mut stack = vec![Step::Enter {
            ty: data_type,
            len,
            nullable: all_null,
            depth: MAX_TYPE_DEPTH,
        }];
        let mut built: Vec<IrColumn> = Vec::new();

        while let Some(step) = stack.pop() {
            match step {
                Step::Enter {
                    ty,
                    len,
                    nullable,
                    depth,
                } => {
                    let remaining = depth.checked_sub(1).ok_or_else(|| {
                        IrError::invalid("schema type exceeds maximum nesting depth")
                    })?;
                    match ty {
                        IrType::Null => built.push(Self::from_null(len)),
                        IrType::Boolean => {
                            let bytes = bytes_for_bits(len);
                            let raw = alloc_zero_raw(bytes)?;
                            built.push(Self::from_bool(raw, 0, len, validity_for(len, nullable)?)?);
                        }
                        IrType::Binary => {
                            let offsets = zero_offsets::<i32>(len)?;
                            // SAFETY: all offsets are 0, matching `RawBuf::empty()`.
                            let leaf =
                                unsafe { BinaryValues::new_unchecked(offsets, RawBuf::empty()) };
                            built.push(Self::from_binary(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::LargeBinary => {
                            let offsets = zero_offsets::<i64>(len)?;
                            // SAFETY: all offsets are 0, matching `RawBuf::empty()`.
                            let leaf =
                                unsafe { BinaryValues::new_unchecked(offsets, RawBuf::empty()) };
                            built
                                .push(Self::from_large_binary(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::Utf8 => {
                            let offsets = zero_offsets::<i32>(len)?;
                            // SAFETY: empty byte span is valid UTF-8 and every offset is 0.
                            let leaf =
                                unsafe { Utf8Values::new_unchecked(offsets, RawBuf::empty()) };
                            built.push(Self::from_utf8(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::LargeUtf8 => {
                            let offsets = zero_offsets::<i64>(len)?;
                            // SAFETY: empty byte span is valid UTF-8 and every offset is 0.
                            let leaf =
                                unsafe { Utf8Values::new_unchecked(offsets, RawBuf::empty()) };
                            built.push(Self::from_large_utf8(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::BinaryView => {
                            let views = alloc_zero_typed::<u128>(len)?;
                            // SAFETY: zeroed view words encode empty inline slices.
                            let leaf =
                                unsafe { BinaryViews::new_unchecked(views, Box::new([]), 0, len) };
                            built.push(Self::from_binary_view(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::Utf8View => {
                            let views = alloc_zero_typed::<u128>(len)?;
                            // SAFETY: zeroed view words encode empty inline UTF-8 strings.
                            let leaf =
                                unsafe { Utf8Views::new_unchecked(views, Box::new([]), 0, len) };
                            built.push(Self::from_utf8_view(leaf, validity_for(len, nullable)?)?);
                        }
                        IrType::List(field) => {
                            stack.push(Step::List { len, nullable });
                            stack.push(Step::Enter {
                                ty: field.data_type(),
                                len: 0,
                                nullable: field.is_nullable(),
                                depth: remaining,
                            });
                        }
                        IrType::LargeList(field) => {
                            stack.push(Step::LargeList { len, nullable });
                            stack.push(Step::Enter {
                                ty: field.data_type(),
                                len: 0,
                                nullable: field.is_nullable(),
                                depth: remaining,
                            });
                        }
                        IrType::ListView(field) => {
                            stack.push(Step::ListView { len, nullable });
                            stack.push(Step::Enter {
                                ty: field.data_type(),
                                len: 0,
                                nullable: field.is_nullable(),
                                depth: remaining,
                            });
                        }
                        IrType::LargeListView(field) => {
                            stack.push(Step::LargeListView { len, nullable });
                            stack.push(Step::Enter {
                                ty: field.data_type(),
                                len: 0,
                                nullable: field.is_nullable(),
                                depth: remaining,
                            });
                        }
                        IrType::FixedSizeList(field, size) => {
                            let factor = usize::try_from(*size)
                                .map_err(|_| IrError::count("fixed-size list", len, usize::MAX))?;
                            let child_len = len.checked_mul(factor).ok_or_else(|| {
                                IrError::count("fixed-size list", len, usize::MAX)
                            })?;
                            stack.push(Step::FixedSizeList {
                                size: *size,
                                len,
                                nullable,
                            });
                            stack.push(Step::Enter {
                                ty: field.data_type(),
                                len: child_len,
                                nullable: field.is_nullable(),
                                depth: remaining,
                            });
                        }
                        IrType::Struct(fields) => {
                            stack.push(Step::Struct {
                                count: fields.len(),
                                len,
                                nullable,
                            });
                            for field in fields.iter().rev() {
                                stack.push(Step::Enter {
                                    ty: field.data_type(),
                                    len,
                                    nullable: field.is_nullable(),
                                    depth: remaining,
                                });
                            }
                        }
                        IrType::Map(map) => {
                            let kv_depth = remaining.checked_sub(1).ok_or_else(|| {
                                IrError::invalid("schema type exceeds maximum nesting depth")
                            })?;
                            stack.push(Step::List { len, nullable });
                            stack.push(Step::Struct {
                                count: 2,
                                len: 0,
                                nullable: false,
                            });
                            stack.push(Step::Enter {
                                ty: map.value.data_type(),
                                len: 0,
                                nullable: map.value.is_nullable(),
                                depth: kv_depth,
                            });
                            stack.push(Step::Enter {
                                ty: map.key.data_type(),
                                len: 0,
                                nullable: map.key.is_nullable(),
                                depth: kv_depth,
                            });
                        }
                        IrType::Dict { key, value, .. } => {
                            let dict_len = usize::from(!nullable && len > 0);
                            stack.push(Step::Dict {
                                key: *key,
                                len,
                                nullable,
                            });
                            stack.push(Step::Enter {
                                ty: value.as_ref(),
                                len: dict_len,
                                nullable: false,
                                depth: remaining,
                            });
                        }
                        other => {
                            built.push(build_fixed_zero(other, len, nullable)?);
                        }
                    }
                }
                Step::List { len, nullable } => {
                    let child = built.pop().expect("list child");
                    let offsets = zero_offsets::<i32>(len)?;
                    built.push(Self::from_list(
                        offsets,
                        child,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::LargeList { len, nullable } => {
                    let child = built.pop().expect("large list child");
                    let offsets = zero_offsets::<i64>(len)?;
                    built.push(Self::from_large_list(
                        offsets,
                        child,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::ListView { len, nullable } => {
                    let child = built.pop().expect("list view child");
                    let ranges = zero_list_view_ranges::<i32>(len)?;
                    built.push(Self::from_list_view(
                        ranges,
                        child,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::LargeListView { len, nullable } => {
                    let child = built.pop().expect("large list view child");
                    let ranges = zero_list_view_ranges::<i64>(len)?;
                    built.push(Self::from_large_list_view(
                        ranges,
                        child,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::FixedSizeList {
                    size,
                    len,
                    nullable,
                } => {
                    let child = built.pop().expect("fixed-size list child");
                    built.push(Self::from_fixed_list(
                        size,
                        child,
                        0,
                        len,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::Struct {
                    count,
                    len,
                    nullable,
                } => {
                    let start = built.len() - count;
                    let children = built.split_off(start);
                    built.push(Self::from_struct(
                        children,
                        0,
                        len,
                        validity_for(len, nullable)?,
                    )?);
                }
                Step::Dict { key, len, nullable } => {
                    let values = SharedDict::new(built.pop().expect("dict values"));
                    let keys = zero_dict_keys(key, len)?;
                    let validity = validity_for(len, nullable)?;
                    // SAFETY: when `nullable` is true, every row is null; otherwise
                    // `len == 0` or `values.len() == 1` and every key is `0`.
                    let leaf = unsafe { Dictionary::new_unchecked(keys, values, 0, len, validity) };
                    built.push(Self::from_dict(leaf));
                }
            }
        }

        Ok(built.pop().expect("root column"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{IrField, IrMap};

    #[test]
    fn builds_empty_and_all_null_columns() {
        let ty = IrType::Struct(
            vec![
                IrField::new("i", IrType::Int32, false),
                IrField::new("s", IrType::Utf8, true),
                IrField::new("v", IrType::Utf8View, true),
                IrField::new(
                    "m",
                    IrType::Map(Box::new(IrMap::new(
                        "entries",
                        IrField::new("k", IrType::Utf8, false),
                        IrField::new("v", IrType::Int64, true),
                        false,
                    ))),
                    true,
                ),
                IrField::new(
                    "d",
                    IrType::Dict {
                        key: DictKey::I32,
                        value: Box::new(IrType::Utf8),
                        ordered: false,
                    },
                    true,
                ),
            ]
            .into_boxed_slice(),
        );
        let empty = IrColumn::empty_for_type(&ty).unwrap();
        assert_eq!(empty.len(), 0);
        empty.validate_type(&ty).unwrap();

        let nulls = IrColumn::all_null(&ty, 4).unwrap();
        assert_eq!(nulls.len(), 4);
        assert_eq!(nulls.null_count(), 4);
        nulls.validate_type(&ty).unwrap();

        let placeholder = IrColumn::filled_zeros(&ty, 3, false).unwrap();
        placeholder
            .validate_field(&IrField::new("root", ty, false))
            .unwrap();

        let dict_ty = IrType::Dict {
            key: DictKey::I32,
            value: Box::new(IrType::Utf8),
            ordered: false,
        };
        let dict_placeholder = IrColumn::filled_zeros(&dict_ty, 2, false).unwrap();
        let IrData::Dict(leaf) = dict_placeholder.data() else {
            panic!("expected dict placeholder");
        };
        assert_eq!(leaf.len(), 2);
        assert!(leaf.validity().is_none());
        assert_eq!(leaf.values().len(), 1);
        assert!(leaf.values().values().validity().is_none());

        let non_null_field = IrField::new("n", IrType::Null, false);
        assert!(
            IrColumn::from_null(0)
                .validate_field(&non_null_field)
                .is_ok()
        );
        assert!(
            IrColumn::from_null(1)
                .validate_field(&non_null_field)
                .is_err()
        );

        let mut max_empty_struct = IrType::Struct(Box::new([]));
        for _ in 1..MAX_TYPE_DEPTH {
            max_empty_struct =
                IrType::Struct(Box::new([IrField::new("s", max_empty_struct, true)]));
        }
        let schema = std::sync::Arc::new(crate::schema::IrSchema::new(vec![IrField::new(
            "root",
            max_empty_struct,
            true,
        )]));
        let empty_batch = crate::IrBatch::empty(std::sync::Arc::clone(&schema)).unwrap();
        let (_, cols, rows) = empty_batch.into_parts();
        crate::IrBatch::try_new(schema, cols, rows).unwrap();
    }
}
