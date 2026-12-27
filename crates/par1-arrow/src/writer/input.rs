//! Zero-copy borrowed [`ColumnInput`] adapter over Arrow [`ArrayData`].

use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field};
use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::buffer::RawBuf;
use par1_ir::schema::IrType;
use par1_writer::{ColumnInput, InputKind, RunEndWidth};

use crate::schema::arrow_to_ir::write_type_from_arrow;

/// Borrows a validity mask from Arrow, omitting an absent or all-valid bitmap.
/// Use [`BitSlice::window`] to select rows relative to the array.
#[inline]
#[must_use]
fn mask(nulls: Option<&arrow_buffer::NullBuffer>) -> Option<BitSlice<'_>> {
    nulls.filter(|n| n.null_count() != 0).map(|n| {
        BitSlice::try_new(n.validity(), n.offset(), n.len())
            .expect("Arrow null buffer bounds match its bitmap")
    })
}

#[derive(Debug, Clone, Copy)]
enum TypeSource<'a> {
    /// Derive `IrType` from `ArrayData::data_type()` only.
    DataOnly,
    /// Borrow pre-converted `IrType` (same-schema fast path and `LeafColumn`).
    Ir(&'a IrType),
    /// Virtual struct of `(key, value)` inside `IrType::Map`.
    IrMapEntries(&'a par1_ir::schema::IrMap),
    /// Borrow the incoming Arrow `Field` to preserve `geoarrow.wkb` metadata
    /// when a batch schema differs from the writer schema.
    Field(&'a Field),
}

/// Borrowed zero-allocation [`ColumnInput`] viewing an Arrow [`ArrayData`].
///
/// Transient buffers (parent struct validity bitmaps, shifted list offsets, and
/// list-view buffers) are borrowed directly via [`ColumnInput::bytes`] without
/// cloning `arrow_buffer::Buffer` reference counts.
///
/// Use [`Self::new`] for raw [`ArrayData`] without Arrow [`Field`] metadata, or
/// [`Self::try_new_with_field`] when field-level extension metadata (such as
/// `geoarrow.wkb` on flat, nested, dictionary, or run-end encoded columns) must
/// be preserved during shredding or [`par1_writer::WriteLeaf::try_from_input`].
#[derive(Debug, Clone, Copy)]
pub struct ArrayInput<'a> {
    data: &'a ArrayData,
    source: TypeSource<'a>,
}

impl<'a> ArrayInput<'a> {
    /// Wraps raw `data` as a borrowed writer input without Arrow [`Field`]
    /// metadata.
    ///
    /// Because Arrow extension metadata (such as `geoarrow.wkb`) lives on
    /// [`Field`] rather than [`ArrayData`], this constructor does not preserve
    /// geospatial declarations and exposes variable-width binary arrays as
    /// plain binary types. Use [`Self::try_new_with_field`] when geospatial or
    /// other field-level extension declarations must be preserved.
    #[inline]
    #[must_use]
    pub const fn new(data: &'a ArrayData) -> Self {
        Self {
            data,
            source: TypeSource::DataOnly,
        }
    }

    /// Wraps `data` paired with its Arrow [`Field`] so field-level extension
    /// metadata (such as `geoarrow.wkb` on flat, nested, dictionary, or
    /// run-end encoded columns) propagates into shredded
    /// [`par1_writer::WriteLeaf`] values.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `field` and `data` have incompatible types, exceed the supported
    /// nesting depth, or attach `geoarrow.wkb` to non-binary storage or a
    /// container field, and [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI)
    /// if either wraps a nested container in `Dictionary` or `RunEndEncoded`.
    pub fn try_new_with_field(data: &'a ArrayData, field: &'a Field) -> Result<Self> {
        crate::schema::depth::check_depth([field.data_type(), data.data_type()])?;
        if !types_compatible(field.data_type(), data.data_type()) {
            return Err(incompatible(field, data.data_type()));
        }
        check_no_encoded_nested(field.data_type())?;
        check_no_encoded_nested(data.data_type())?;
        check_field_extensions(field)?;
        Ok(Self::with_field(data, field))
    }

    /// Wraps `data` paired with a pre-converted schema [`IrType`] so geospatial
    /// annotations propagate into shredded [`par1_writer::WriteLeaf`] values
    /// without re-parsing `geoarrow.wkb` metadata.
    #[inline]
    #[must_use]
    pub(crate) const fn with_ir_type(data: &'a ArrayData, ty: &'a IrType) -> Self {
        Self {
            data,
            source: TypeSource::Ir(ty),
        }
    }

    /// Wraps `data` paired with its Arrow [`Field`] so `geoarrow.wkb` extension
    /// metadata on incoming batches propagates into shredded leaves.
    #[inline]
    #[must_use]
    pub(crate) const fn with_field(data: &'a ArrayData, field: &'a Field) -> Self {
        Self {
            data,
            source: TypeSource::Field(field),
        }
    }

    #[inline]
    fn buf(self, index: usize) -> Result<&'a Buffer> {
        self.data.buffers().get(index).ok_or_else(layout_error)
    }

    #[inline]
    fn child_data(self, index: usize) -> Result<&'a ArrayData> {
        self.data.child_data().get(index).ok_or_else(layout_error)
    }

    fn list_child_source(self) -> TypeSource<'a> {
        match self.source {
            TypeSource::DataOnly | TypeSource::IrMapEntries(_) => TypeSource::DataOnly,
            TypeSource::Ir(ty) => ty
                .list_element()
                .map_or(TypeSource::DataOnly, |f| TypeSource::Ir(f.data_type())),
            TypeSource::Field(field) => match field.data_type() {
                DataType::List(c)
                | DataType::LargeList(c)
                | DataType::ListView(c)
                | DataType::LargeListView(c)
                | DataType::FixedSizeList(c, _) => TypeSource::Field(c.as_ref()),
                _ => TypeSource::DataOnly,
            },
        }
    }

    fn map_entries_source(self) -> TypeSource<'a> {
        match self.source {
            TypeSource::Ir(IrType::Map(map)) => TypeSource::IrMapEntries(map),
            TypeSource::Field(field) => match field.data_type() {
                DataType::Map(entries, _) => TypeSource::Field(entries.as_ref()),
                _ => TypeSource::DataOnly,
            },
            _ => TypeSource::DataOnly,
        }
    }
}

impl<'a> ColumnInput for ArrayInput<'a> {
    type Buf = &'a Buffer;

    #[inline]
    fn offset(&self) -> usize {
        self.data.offset()
    }

    #[inline]
    fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn validity(&self) -> Option<BitSlice<'_>> {
        mask(self.data.nulls())
    }

    #[inline]
    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.data
            .nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| (n.buffer(), n.offset()))
    }

    #[inline]
    fn ends_validity(&self) -> Option<BitSlice<'_>> {
        match self.data.data_type() {
            DataType::RunEndEncoded(..) => self
                .data
                .child_data()
                .first()
                .and_then(|child| mask(child.nulls())),
            _ => None,
        }
    }

    fn leaf_type(&self) -> Result<IrType> {
        let ty = write_type_from_arrow(self.data.data_type())?;
        match self.source {
            TypeSource::DataOnly | TypeSource::IrMapEntries(_) => Ok(ty),
            TypeSource::Ir(ir_ty) => ty.with_geospatial_from(ir_ty),
            TypeSource::Field(field) => {
                let (_, ext_field) = crate::schema::arrow_to_ir::unwrap_write_field_ext(field)?;
                if let Some(ext) = ext_field
                    && let Some(geo) = crate::schema::geoarrow::geospatial_from_arrow_metadata(
                        field.name(),
                        ext.metadata(),
                        &ty,
                    )?
                {
                    return ty.with_geospatial(geo);
                }
                Ok(ty)
            }
        }
    }

    fn kind(&self) -> Result<InputKind<Self>> {
        use DataType as A;
        Ok(match self.data.data_type() {
            A::Null => InputKind::Null,
            A::Boolean => InputKind::Bool(self.buf(0)?),
            A::Int8
            | A::UInt8
            | A::Int16
            | A::UInt16
            | A::Float16
            | A::Int32
            | A::UInt32
            | A::Float32
            | A::Date32
            | A::Time32(_)
            | A::Decimal32(..)
            | A::Int64
            | A::UInt64
            | A::Float64
            | A::Date64
            | A::Time64(_)
            | A::Timestamp(..)
            | A::Duration(_)
            | A::Decimal64(..)
            | A::Interval(_)
            | A::Decimal128(..)
            | A::Decimal256(..)
            | A::FixedSizeBinary(_) => {
                let ir =
                    write_type_from_arrow(self.data.data_type()).map_err(|_| layout_error())?;
                let (width, align_log2) =
                    par1_ir::schema::fixed_layout_of(&ir).ok_or_else(layout_error)?;
                InputKind::Fixed {
                    width,
                    align_log2,
                    data: self.buf(0)?,
                }
            }
            A::Binary | A::Utf8 => InputKind::Bytes32 {
                offsets: self.buf(0)?,
                values: self.buf(1)?,
            },
            A::LargeBinary | A::LargeUtf8 => InputKind::Bytes64 {
                offsets: self.buf(0)?,
                values: self.buf(1)?,
            },
            A::BinaryView | A::Utf8View => InputKind::ByteView {
                views: self.buf(0)?,
            },
            A::FixedSizeList(_, size) => InputKind::FixedList {
                size: u32::try_from(*size).map_err(|_| layout_error())?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.list_child_source(),
                },
            },
            A::List(_) => InputKind::List32 {
                offsets: self.buf(0)?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.list_child_source(),
                },
            },
            A::Map(..) => InputKind::List32 {
                offsets: self.buf(0)?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.map_entries_source(),
                },
            },
            A::LargeList(_) => InputKind::List64 {
                offsets: self.buf(0)?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.list_child_source(),
                },
            },
            A::ListView(_) => InputKind::ListView32 {
                offsets: self.buf(0)?,
                sizes: self.buf(1)?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.list_child_source(),
                },
            },
            A::LargeListView(_) => InputKind::ListView64 {
                offsets: self.buf(0)?,
                sizes: self.buf(1)?,
                child: Self {
                    data: self.child_data(0)?,
                    source: self.list_child_source(),
                },
            },
            A::Struct(_) => InputKind::Struct {
                child_count: self.data.child_data().len(),
            },
            A::Dictionary(key, _) => {
                let key =
                    crate::schema::arrow_to_ir::arrow_dict_key(key).ok_or_else(layout_error)?;
                let keys_len = self
                    .data
                    .offset()
                    .checked_add(self.data.len())
                    .ok_or_else(layout_error)?;
                InputKind::Dict {
                    key,
                    keys: self.buf(0)?,
                    keys_offset: 0,
                    keys_len,
                    values: Self::new(self.child_data(0)?),
                }
            }
            A::RunEndEncoded(run_ends, _) => {
                let width = match run_ends.data_type() {
                    A::Int16 => RunEndWidth::I16,
                    A::Int32 => RunEndWidth::I32,
                    A::Int64 => RunEndWidth::I64,
                    _ => return Err(layout_error()),
                };
                let ends_data = self.child_data(0)?;
                let vals_data = self.child_data(1)?;
                let ends = ends_data.buffers().first().ok_or_else(layout_error)?;
                InputKind::RunEnd {
                    width,
                    ends,
                    ends_offset: ends_data.offset(),
                    ends_len: ends_data.len(),
                    values: Self::new(vals_data),
                }
            }
            ty @ A::Union(..) => return Err(unsupported(ty)),
        })
    }

    #[inline]
    fn child(&self, index: usize) -> Self {
        let source = match self.source {
            TypeSource::DataOnly => TypeSource::DataOnly,
            TypeSource::Ir(IrType::Struct(fields)) => fields
                .get(index)
                .map_or(TypeSource::DataOnly, |f| TypeSource::Ir(f.data_type())),
            TypeSource::IrMapEntries(map) => match index {
                0 => TypeSource::Ir(map.key.data_type()),
                1 => TypeSource::Ir(map.value.data_type()),
                _ => TypeSource::DataOnly,
            },
            TypeSource::Ir(_) => TypeSource::DataOnly,
            TypeSource::Field(field) => match field.data_type() {
                DataType::Struct(fields) => fields
                    .get(index)
                    .map_or(TypeSource::DataOnly, |f| TypeSource::Field(f.as_ref())),
                _ => TypeSource::DataOnly,
            },
        };
        Self {
            data: &self.data.child_data()[index],
            source,
        }
    }

    #[inline]
    fn variadic_len(&self) -> usize {
        match self.data.data_type() {
            DataType::BinaryView | DataType::Utf8View => {
                self.data.buffers().len().saturating_sub(1)
            }
            _ => 0,
        }
    }

    #[inline]
    fn variadic_buf(&self, index: usize) -> Self::Buf {
        &self.data.buffers()[1 + index]
    }

    #[inline]
    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        buf.as_slice()
    }

    #[inline]
    fn to_raw_buf(&self, buf: Self::Buf) -> RawBuf {
        if buf.is_empty() {
            return RawBuf::empty();
        }
        RawBuf::from_owner(crate::ArrowBufferOwner::new(buf.clone()))
    }
}

pub(crate) fn logical_type(mut data_type: &DataType) -> &DataType {
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            d => return d,
        }
    }
}

pub(crate) fn incompatible(field: &Field, array: &DataType) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible type. Field '{}' has type {}, array has type {array}",
        field.name(),
        logical_type(field.data_type()),
    ))
}

pub(crate) fn types_compatible(field: &DataType, array: &DataType) -> bool {
    use DataType::{
        Binary, BinaryView, FixedSizeList, LargeBinary, LargeList, LargeListView, LargeUtf8, List,
        ListView, Map, Struct, Utf8, Utf8View,
    };

    match (logical_type(field), logical_type(array)) {
        (Struct(f), Struct(a)) => {
            f.len() == a.len()
                && f.iter()
                    .zip(a)
                    .all(|(f, a)| types_compatible(f.data_type(), a.data_type()))
        }
        (List(f), List(a))
        | (LargeList(f), LargeList(a))
        | (ListView(f), ListView(a))
        | (LargeListView(f), LargeListView(a)) => types_compatible(f.data_type(), a.data_type()),
        (FixedSizeList(f, fl), FixedSizeList(a, al)) if fl == al => {
            types_compatible(f.data_type(), a.data_type())
        }
        (Map(f, fs), Map(a, as_)) if fs == as_ => types_compatible(f.data_type(), a.data_type()),
        (Utf8 | Utf8View | LargeUtf8, Utf8 | Utf8View | LargeUtf8)
        | (Binary | BinaryView | LargeBinary, Binary | BinaryView | LargeBinary) => true,
        (f, a) => f.equals_datatype(a),
    }
}

pub(crate) fn check_no_encoded_nested(root: &DataType) -> Result<()> {
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        match ty {
            DataType::Dictionary(..) | DataType::RunEndEncoded(..) => {
                if logical_type(ty).is_nested() {
                    return Err(unsupported(ty));
                }
            }
            DataType::Struct(fields) => stack.extend(fields.iter().map(|f| f.data_type())),
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _) => stack.push(f.data_type()),
            _ => {}
        }
    }
    Ok(())
}

/// Validates that any `geoarrow.wkb` extension declared on `field` (or any
/// nested child, including `Map` entries and `RunEndEncoded` inner values)
/// targets variable-width binary storage before array buffers are touched.
///
/// Semantic compatibility (kind, CRS, algorithm, and target column rules) is
/// enforced uniformly by `ColumnEncoder::check` once `ArrayInput` carries the
/// parsed geospatial `IrType` onto each shredded leaf.
pub(crate) fn check_field_extensions(field: &Field) -> Result<()> {
    use DataType as A;

    use crate::schema::arrow_to_ir::unwrap_write_field_ext;
    use crate::schema::geoarrow::{ARROW_EXTENSION_NAME_KEY, GEOARROW_WKB_EXTENSION_NAME};

    let (got_ty, ext_field) = unwrap_write_field_ext(field)?;
    let has_geoarrow_wkb = ext_field.is_some_and(|ext| {
        ext.metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .is_some_and(|name| name == GEOARROW_WKB_EXTENSION_NAME)
    });
    if has_geoarrow_wkb
        && !matches!(
            logical_type(got_ty),
            A::Binary | A::LargeBinary | A::BinaryView
        )
    {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Geospatial extension '{GEOARROW_WKB_EXTENSION_NAME}' on field {:?} requires Binary, LargeBinary, or BinaryView storage, found {got_ty}",
            field.name(),
        )));
    }

    match got_ty {
        A::Struct(children) => {
            for child in children {
                check_field_extensions(child.as_ref())?;
            }
            Ok(())
        }
        A::List(child)
        | A::LargeList(child)
        | A::ListView(child)
        | A::LargeListView(child)
        | A::FixedSizeList(child, _) => check_field_extensions(child.as_ref()),
        A::Map(entries, _) => {
            let (entries_ty, entries_ext) = unwrap_write_field_ext(entries.as_ref())?;
            if entries_ext.is_some_and(|ext| {
                ext.metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .is_some_and(|name| name == GEOARROW_WKB_EXTENSION_NAME)
            }) {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Geospatial extension '{GEOARROW_WKB_EXTENSION_NAME}' is not valid on Map entries field {:?}",
                    entries.name(),
                )));
            }
            if let A::Struct(kv) = entries_ty {
                for child in kv {
                    check_field_extensions(child.as_ref())?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn layout_error() -> ParquetError {
    ParquetError::invalid_input("Inconsistent Arrow buffer layout")
}

fn unsupported(ty: &DataType) -> ParquetError {
    ParquetError::nyi_fmt(format_args!("par1 cannot write {ty} columns yet"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, StringViewArray};
    use arrow_buffer::NullBuffer;
    use arrow_schema::Field;
    use par1_writer::{FlatLeafValues, LeafPayload, shred_column};

    #[test]
    fn mask_omits_all_valid_and_preserves_sliced_offsets() {
        assert!(mask(None).is_none());
        assert!(mask(Some(&NullBuffer::new_valid(9))).is_none());
        let nulls = NullBuffer::from(vec![true, false, true, true, false, true]);
        let nulls = nulls.slice(1, 5);
        let mask = mask(Some(&nulls)).unwrap();
        assert_eq!(mask.valid_count(), 3);
        assert_eq!(mask.verify().known_valid_count(), Some(3));
        let window = mask.window(1, 3).unwrap();
        assert_eq!(window.valid_runs().collect::<Vec<_>>(), [(0, 2)]);
        assert!(mask.window(4, 2).is_err());
    }

    #[test]
    fn sliced_views_and_payload_buffers_are_pinned() {
        let array = StringViewArray::from(vec![
            "ignored",
            "a long string stored outside the view",
            "short",
        ]);
        let sliced = array.slice(1, 2);
        let view_ptr = sliced.views().as_ptr();
        let data_ptr = sliced.data_buffers()[0].as_ptr();
        let data = sliced.to_data();
        let field = crate::schema::arrow_to_ir::write_field_from_arrow(&Field::new(
            "s",
            DataType::Utf8View,
            false,
        ))
        .unwrap();
        let leaves = shred_column(&field, ArrayInput::new(&data)).unwrap();
        drop((data, array, sliced));
        let LeafPayload::Flat(FlatLeafValues::ByteView { views, buffers }) = leaves[0].payload()
        else {
            panic!("expected byte views")
        };
        assert_eq!(views.as_slice().as_ptr(), view_ptr);
        assert_eq!(buffers[0].as_bytes().as_ptr(), data_ptr);
        assert_eq!(
            buffers[0].as_bytes(),
            b"a long string stored outside the view"
        );
    }
}
