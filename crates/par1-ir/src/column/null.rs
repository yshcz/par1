use crate::bit::bytes_for_bits;
use crate::buffer::{IrBuf, RawBuf};
use crate::column::IrColumn;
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

fn validity_for(len: usize, nullable: bool) -> Result<Option<Validity>> {
    if nullable {
        Validity::all_null(len)
    } else {
        Ok(None)
    }
}

fn alloc_zero_aligned(bytes: usize, align_log2: u8) -> Result<RawBuf> {
    let align = 1usize << align_log2;
    debug_assert!(bytes.is_multiple_of(align));
    match align {
        1 => alloc_zero_raw(bytes),
        2 => Ok(alloc_zero_typed::<u16>(bytes / 2)?.into_raw()),
        4 => Ok(alloc_zero_typed::<u32>(bytes / 4)?.into_raw()),
        8 => Ok(alloc_zero_typed::<u64>(bytes / 8)?.into_raw()),
        16 => Ok(alloc_zero_typed::<u128>(bytes / 16)?.into_raw()),
        _ => unreachable!("fixed scalar alignment exceeds 16 bytes"),
    }
}

unsafe fn zero_offset_col<O: Offset + crate::column::Scalar, L>(
    len: usize,
    nullable: bool,
    wrap: unsafe fn(Offsets<O>, RawBuf) -> L,
    build: fn(L, Option<Validity>) -> Result<IrColumn>,
) -> Result<IrColumn> {
    let offsets = zero_offsets::<O>(len)?;
    // SAFETY: caller guarantees `wrap` accepts all-zero offsets into an empty `RawBuf`.
    let leaf = unsafe { wrap(offsets, RawBuf::empty()) };
    build(leaf, validity_for(len, nullable)?)
}

unsafe fn zero_view_col<L>(
    len: usize,
    nullable: bool,
    wrap: unsafe fn(IrBuf<u128>, Box<[RawBuf]>, usize, usize) -> L,
    build: fn(L, Option<Validity>) -> Result<IrColumn>,
) -> Result<IrColumn> {
    let views = alloc_zero_typed::<u128>(len)?;
    // SAFETY: caller guarantees `wrap` accepts zeroed inline view words with no backing slabs.
    let leaf = unsafe { wrap(views, Box::new([]), 0, len) };
    build(leaf, validity_for(len, nullable)?)
}

fn build_fixed_zero(ty: &IrType, len: usize, nullable: bool) -> Result<IrColumn> {
    let (width, align_log2) =
        fixed_layout_of(ty).ok_or_else(|| IrError::invalid("expected fixed type"))?;
    let width =
        usize::try_from(width).map_err(|_| IrError::count("all-null width", len, usize::MAX))?;
    let bytes = len
        .checked_mul(width)
        .ok_or_else(|| IrError::count("all-null bytes", len, usize::MAX))?;
    let validity = validity_for(len, nullable)?;
    let buf = if width == 0 || len == 0 {
        RawBuf::empty()
    } else {
        alloc_zero_aligned(bytes, align_log2)?
    };
    IrColumn::from_fixed(ty, buf, 0, len, validity)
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
        enum BuildKind {
            List,
            LargeList,
            ListView,
            LargeListView,
            FixedSizeList(u32),
            Struct(usize),
            Dict(DictKey),
        }
        enum Step<'a> {
            Enter {
                ty: &'a IrType,
                len: usize,
                nullable: bool,
                depth: usize,
            },
            Finish {
                kind: BuildKind,
                len: usize,
                nullable: bool,
            },
        }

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
                            // SAFETY: all-zero offsets reference only `RawBuf::empty()`.
                            built.push(unsafe {
                                zero_offset_col::<i32, _>(
                                    len,
                                    nullable,
                                    BinaryValues::new_unchecked,
                                    Self::from_binary,
                                )?
                            });
                        }
                        IrType::LargeBinary => {
                            // SAFETY: all-zero offsets reference only `RawBuf::empty()`.
                            built.push(unsafe {
                                zero_offset_col::<i64, _>(
                                    len,
                                    nullable,
                                    BinaryValues::new_unchecked,
                                    Self::from_large_binary,
                                )?
                            });
                        }
                        IrType::Utf8 => {
                            // SAFETY: all-zero offsets reference only the empty UTF-8 span.
                            built.push(unsafe {
                                zero_offset_col::<i32, _>(
                                    len,
                                    nullable,
                                    Utf8Values::new_unchecked,
                                    Self::from_utf8,
                                )?
                            });
                        }
                        IrType::LargeUtf8 => {
                            // SAFETY: all-zero offsets reference only the empty UTF-8 span.
                            built.push(unsafe {
                                zero_offset_col::<i64, _>(
                                    len,
                                    nullable,
                                    Utf8Values::new_unchecked,
                                    Self::from_large_utf8,
                                )?
                            });
                        }
                        IrType::BinaryView => {
                            // SAFETY: zeroed view words encode empty inline slices.
                            built.push(unsafe {
                                zero_view_col(
                                    len,
                                    nullable,
                                    BinaryViews::new_unchecked,
                                    Self::from_binary_view,
                                )?
                            });
                        }
                        IrType::Utf8View => {
                            // SAFETY: zeroed view words encode empty inline UTF-8 strings.
                            built.push(unsafe {
                                zero_view_col(
                                    len,
                                    nullable,
                                    Utf8Views::new_unchecked,
                                    Self::from_utf8_view,
                                )?
                            });
                        }
                        IrType::List(field)
                        | IrType::LargeList(field)
                        | IrType::ListView(field)
                        | IrType::LargeListView(field) => {
                            let kind = match ty {
                                IrType::List(_) => BuildKind::List,
                                IrType::LargeList(_) => BuildKind::LargeList,
                                IrType::ListView(_) => BuildKind::ListView,
                                IrType::LargeListView(_) => BuildKind::LargeListView,
                                _ => unreachable!("matched variable list variant above"),
                            };
                            stack.push(Step::Finish {
                                kind,
                                len,
                                nullable,
                            });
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
                            stack.push(Step::Finish {
                                kind: BuildKind::FixedSizeList(*size),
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
                            stack.push(Step::Finish {
                                kind: BuildKind::Struct(fields.len()),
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
                            stack.push(Step::Finish {
                                kind: BuildKind::List,
                                len,
                                nullable,
                            });
                            stack.push(Step::Finish {
                                kind: BuildKind::Struct(2),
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
                            stack.push(Step::Finish {
                                kind: BuildKind::Dict(*key),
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
                Step::Finish {
                    kind,
                    len,
                    nullable,
                } => {
                    let validity = validity_for(len, nullable)?;
                    let col = match kind {
                        BuildKind::List => {
                            let child = built.pop().expect("list child");
                            Self::from_list(zero_offsets::<i32>(len)?, child, validity)?
                        }
                        BuildKind::LargeList => {
                            let child = built.pop().expect("large list child");
                            Self::from_large_list(zero_offsets::<i64>(len)?, child, validity)?
                        }
                        BuildKind::ListView => {
                            let child = built.pop().expect("list view child");
                            Self::from_list_view(
                                zero_list_view_ranges::<i32>(len)?,
                                child,
                                validity,
                            )?
                        }
                        BuildKind::LargeListView => {
                            let child = built.pop().expect("large list view child");
                            Self::from_large_list_view(
                                zero_list_view_ranges::<i64>(len)?,
                                child,
                                validity,
                            )?
                        }
                        BuildKind::FixedSizeList(size) => {
                            let child = built.pop().expect("fixed-size list child");
                            Self::from_fixed_list(size, child, 0, len, validity)?
                        }
                        BuildKind::Struct(count) => {
                            let start = built.len() - count;
                            Self::from_struct(built.split_off(start), 0, len, validity)?
                        }
                        BuildKind::Dict(key) => {
                            let values = SharedDict::new(built.pop().expect("dict values"));
                            let keys = zero_dict_keys(key, len)?;
                            // SAFETY: when `nullable` is true, every row is null; otherwise
                            // `len == 0` or `values.len() == 1` and every key is `0`.
                            let leaf = unsafe {
                                Dictionary::new_unchecked(keys, values, 0, len, validity)
                            };
                            Self::from_dict(leaf)
                        }
                    };
                    built.push(col);
                }
            }
        }

        Ok(built.pop().expect("root column"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::IrData;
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
