//! Column builders, readers, wrappers, and trait implementations for Parquet
//! `GEOMETRY` and `GEOGRAPHY` WKB columns.

use std::marker::PhantomData;

use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::IrColumn;
use par1_ir::geospatial::GeospatialKind;
use par1_ir::schema::{IrField, IrType};

use super::{BytesBuilder, BytesReader, OptionReader};
use crate::__rt::BindMetadata;
use crate::cols::GeospatialCol;
use crate::pred::ColumnStep;
use crate::{
    ColumnBuilder, ColumnReader, ParquetFieldCol, ParquetListElement, ParquetType,
    ParquetValueRead, ParquetValueWrite, check_expected_type_with_metadata,
};

/// Wrapper around raw Well-Known Binary (WKB) bytes representing a planar
/// Parquet `GEOMETRY` value (default CRS `OGC:CRS84`).
///
/// Use `Geometry<T>` directly in row structs, lists (`Vec<Geometry>`), and maps
/// (`HashMap<String, Geometry>`), or pair it with
/// `#[parquet(geometry(crs = "..."))]` on a struct field to declare a custom
/// CRS. Supported byte storages `T` are `Vec<u8>`, `&[u8]`, and
/// [`bytes::Bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Geometry<T = Vec<u8>>(pub T);

impl<T> Geometry<T> {
    /// Wraps raw WKB bytes as a planar `Geometry`.
    #[inline]
    #[must_use]
    pub const fn new(wkb: T) -> Self {
        Self(wkb)
    }

    /// Consumes the wrapper and returns the inner WKB buffer.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }

    /// Borrows the underlying WKB bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8]
    where
        T: AsRef<[u8]>,
    {
        self.0.as_ref()
    }
}

impl<T: AsRef<[u8]>> AsRef<[u8]> for Geometry<T> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl<T> From<T> for Geometry<T> {
    #[inline]
    fn from(wkb: T) -> Self {
        Self(wkb)
    }
}

/// Wrapper around raw Well-Known Binary (WKB) bytes representing a geodesic
/// Parquet `GEOGRAPHY` value (default CRS `OGC:CRS84`, `SPHERICAL` edges).
///
/// Use `Geography<T>` directly in row structs, lists (`Vec<Geography>`), and
/// maps (`HashMap<String, Geography>`), or pair it with
/// `#[parquet(geography(crs = "...", algorithm = "..."))]` on a struct field to
/// declare a custom CRS or edge interpolation algorithm. Supported byte
/// storages `T` are `Vec<u8>`, `&[u8]`, and [`bytes::Bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Geography<T = Vec<u8>>(pub T);

impl<T> Geography<T> {
    /// Wraps raw WKB bytes as a geodesic `Geography`.
    #[inline]
    #[must_use]
    pub const fn new(wkb: T) -> Self {
        Self(wkb)
    }

    /// Consumes the wrapper and returns the inner WKB buffer.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }

    /// Borrows the underlying WKB bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8]
    where
        T: AsRef<[u8]>,
    {
        self.0.as_ref()
    }
}

impl<T: AsRef<[u8]>> AsRef<[u8]> for Geography<T> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl<T> From<T> for Geography<T> {
    #[inline]
    fn from(wkb: T) -> Self {
        Self(wkb)
    }
}

/// Column write accumulator for [`Geometry`] and [`Geography`] WKB values.
#[derive(Debug, Default)]
pub struct WkbBuilder {
    inner: BytesBuilder,
}

macro_rules! impl_wkb_builder {
    ($wrapper:ident) => {
        impl<T: AsRef<[u8]>> ColumnBuilder<$wrapper<T>> for WkbBuilder {
            #[inline]
            fn reserve(&mut self, additional: usize) {
                <BytesBuilder as ColumnBuilder<&[u8]>>::reserve(&mut self.inner, additional);
            }

            #[inline]
            fn push(&mut self, value: &$wrapper<T>) -> Result<()> {
                let bytes: &[u8] = value.0.as_ref();
                <BytesBuilder as ColumnBuilder<&[u8]>>::push(&mut self.inner, &bytes)
            }

            #[inline]
            fn push_null_slot(&mut self) {
                <BytesBuilder as ColumnBuilder<&[u8]>>::push_null_slot(&mut self.inner);
            }

            #[inline]
            fn len(&self) -> usize {
                <BytesBuilder as ColumnBuilder<&[u8]>>::len(&self.inner)
            }

            #[inline]
            fn truncate(&mut self, len: usize) {
                <BytesBuilder as ColumnBuilder<&[u8]>>::truncate(&mut self.inner, len);
            }

            fn finish(&mut self) -> Result<IrColumn> {
                <BytesBuilder as ColumnBuilder<&[u8]>>::finish(&mut self.inner)
            }
        }
    };
}

impl_wkb_builder!(Geometry);
impl_wkb_builder!(Geography);

/// Per-batch bound reader yielding [`Geometry<T>`] values from a Parquet
/// `GEOMETRY` column across `Binary`, `LargeBinary`, `BinaryView`, and `Dict`
/// layouts.
#[derive(Debug)]
pub struct GeometryReader<'a, T = Vec<u8>> {
    inner: BytesReader<'a>,
    _marker: PhantomData<fn() -> T>,
}

impl<'a, T> GeometryReader<'a, T> {
    const fn new(inner: BytesReader<'a>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }
}

impl<'a, T> ColumnReader<'a, Geometry<T>> for GeometryReader<'a, T>
where
    BytesReader<'a>: ColumnReader<'a, T>,
{
    #[inline]
    fn len(&self) -> usize {
        <BytesReader<'a> as ColumnReader<'a, T>>::len(&self.inner)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <BytesReader<'a> as ColumnReader<'a, T>>::is_null(&self.inner, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Geometry<T>> {
        <BytesReader<'a> as ColumnReader<'a, T>>::read(&self.inner, index).map(Geometry)
    }
}

/// Per-batch bound reader yielding [`Geography<T>`] values from a Parquet
/// `GEOGRAPHY` column across `Binary`, `LargeBinary`, `BinaryView`, and `Dict`
/// layouts.
#[derive(Debug)]
pub struct GeographyReader<'a, T = Vec<u8>> {
    inner: BytesReader<'a>,
    _marker: PhantomData<fn() -> T>,
}

impl<'a, T> GeographyReader<'a, T> {
    const fn new(inner: BytesReader<'a>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }
}

impl<'a, T> ColumnReader<'a, Geography<T>> for GeographyReader<'a, T>
where
    BytesReader<'a>: ColumnReader<'a, T>,
{
    #[inline]
    fn len(&self) -> usize {
        <BytesReader<'a> as ColumnReader<'a, T>>::len(&self.inner)
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        <BytesReader<'a> as ColumnReader<'a, T>>::is_null(&self.inner, index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Geography<T>> {
        <BytesReader<'a> as ColumnReader<'a, T>>::read(&self.inner, index).map(Geography)
    }
}

/// Compile-time check for `#[parquet(geometry)]` (`IrType::Geometry`).
///
/// Implemented for `Vec<u8>`, `&[u8]`, [`bytes::Bytes`], [`Geometry<T>`] over
/// those byte storages, and their `Option` wrappers. Rejects non-byte types,
/// fixed-size arrays, containers, and [`Geography`]:
///
/// ```compile_fail
/// fn require<T: par1_row::GeometryTarget>() {}
/// require::<String>();
/// ```
///
/// ```compile_fail
/// fn require<T: par1_row::GeometryTarget>() {}
/// require::<[u8; 16]>();
/// ```
///
/// ```compile_fail
/// fn require<T: par1_row::GeometryTarget>() {}
/// require::<par1_row::Geography>();
/// ```
pub trait GeometryTarget: ParquetType {}

impl GeometryTarget for Vec<u8> {}
impl GeometryTarget for &[u8] {}
impl GeometryTarget for Bytes {}
impl<T: GeometryTarget> GeometryTarget for Option<T> {}

/// Per-batch strict `IrType::Geometry` reader binder used for fields annotated
/// with `#[parquet(geometry)]`.
///
/// Unlike plain byte reads (`ParquetValueRead` on `Vec<u8>`, `&[u8]`, `Bytes`),
/// this trait requires `IrType::Geometry` storage and rejects plain `Binary`,
/// `Utf8`, `FixedSizeBinary`, and `Geography` columns. CRS compatibility is
/// verified separately by the derived field binding via
/// [`check_expected_type_with_metadata`].
pub trait GeometryRead<'a>: GeometryTarget + Sized {
    /// Bound column reader decoding `IrType::Geometry` into `Self`.
    type GeometryReader: ColumnReader<'a, Self>;

    /// Binds a `GEOMETRY` column across `Binary`, `LargeBinary`, `BinaryView`,
    /// and `Dict` layouts.
    fn bind_geometry(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeometryReader>;
}

impl<'a> GeometryRead<'a> for Vec<u8> {
    type GeometryReader = BytesReader<'a>;

    fn bind_geometry(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeometryReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geometry)
    }
}

impl<'a> GeometryRead<'a> for &'a [u8] {
    type GeometryReader = BytesReader<'a>;

    fn bind_geometry(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeometryReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geometry)
    }
}

impl<'a> GeometryRead<'a> for Bytes {
    type GeometryReader = BytesReader<'a>;

    fn bind_geometry(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeometryReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geometry)
    }
}

impl<'a, T: GeometryRead<'a>> GeometryRead<'a> for Option<T> {
    type GeometryReader = OptionReader<T::GeometryReader>;

    fn bind_geometry(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeometryReader> {
        Ok(OptionReader::new(T::bind_geometry(field, column)?))
    }
}

/// Compile-time check for `#[parquet(geography)]` (`IrType::Geography`).
///
/// Implemented for `Vec<u8>`, `&[u8]`, [`bytes::Bytes`], [`Geography<T>`] over
/// those byte storages, and their `Option` wrappers. Rejects non-byte types,
/// fixed-size arrays, containers, and [`Geometry`]:
///
/// ```compile_fail
/// fn require<T: par1_row::GeographyTarget>() {}
/// require::<String>();
/// ```
///
/// ```compile_fail
/// fn require<T: par1_row::GeographyTarget>() {}
/// require::<[u8; 16]>();
/// ```
///
/// ```compile_fail
/// fn require<T: par1_row::GeographyTarget>() {}
/// require::<par1_row::Geometry>();
/// ```
pub trait GeographyTarget: ParquetType {}

impl GeographyTarget for Vec<u8> {}
impl GeographyTarget for &[u8] {}
impl GeographyTarget for Bytes {}
impl<T: GeographyTarget> GeographyTarget for Option<T> {}

/// Per-batch strict `IrType::Geography` reader binder used for fields annotated
/// with `#[parquet(geography)]`.
///
/// Unlike plain byte reads (`ParquetValueRead` on `Vec<u8>`, `&[u8]`, `Bytes`),
/// this trait requires `IrType::Geography` storage and rejects plain `Binary`,
/// `Utf8`, `FixedSizeBinary`, and `Geometry` columns. CRS and edge
/// interpolation compatibility are verified separately by the derived field
/// binding via [`check_expected_type_with_metadata`].
pub trait GeographyRead<'a>: GeographyTarget + Sized {
    /// Bound column reader decoding `IrType::Geography` into `Self`.
    type GeographyReader: ColumnReader<'a, Self>;

    /// Binds a `GEOGRAPHY` column across `Binary`, `LargeBinary`, `BinaryView`,
    /// and `Dict` layouts.
    fn bind_geography(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeographyReader>;
}

impl<'a> GeographyRead<'a> for Vec<u8> {
    type GeographyReader = BytesReader<'a>;

    fn bind_geography(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeographyReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geography)
    }
}

impl<'a> GeographyRead<'a> for &'a [u8] {
    type GeographyReader = BytesReader<'a>;

    fn bind_geography(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeographyReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geography)
    }
}

impl<'a> GeographyRead<'a> for Bytes {
    type GeographyReader = BytesReader<'a>;

    fn bind_geography(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeographyReader> {
        BytesReader::bind_geospatial(field, column, GeospatialKind::Geography)
    }
}

impl<'a, T: GeographyRead<'a>> GeographyRead<'a> for Option<T> {
    type GeographyReader = OptionReader<T::GeographyReader>;

    fn bind_geography(field: &'a IrField, column: &'a IrColumn) -> Result<Self::GeographyReader> {
        Ok(OptionReader::new(T::bind_geography(field, column)?))
    }
}

macro_rules! impl_geometry_storage {
    ($($storage:ty),+ $(,)?) => {$(
        impl ParquetType for Geometry<$storage> {
            fn data_type() -> IrType {
                IrType::geometry(None)
            }
        }

        impl ParquetListElement for Geometry<$storage> {}

        impl ParquetValueWrite for Geometry<$storage> {
            type Builder = WkbBuilder;
        }

        impl ParquetFieldCol for Geometry<$storage> {
            type Handle = GeospatialCol;

            fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
                GeospatialCol::from_steps(steps)
            }
        }

        impl GeometryTarget for Geometry<$storage> {}
    )+};
}

macro_rules! impl_geography_storage {
    ($($storage:ty),+ $(,)?) => {$(
        impl ParquetType for Geography<$storage> {
            fn data_type() -> IrType {
                IrType::geography(None, None)
            }
        }

        impl ParquetListElement for Geography<$storage> {}

        impl ParquetValueWrite for Geography<$storage> {
            type Builder = WkbBuilder;
        }

        impl ParquetFieldCol for Geography<$storage> {
            type Handle = GeospatialCol;

            fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
                GeospatialCol::from_steps(steps)
            }
        }

        impl GeographyTarget for Geography<$storage> {}
    )+};
}

impl_geometry_storage!(Vec<u8>, &[u8], Bytes);
impl_geography_storage!(Vec<u8>, &[u8], Bytes);

macro_rules! impl_geometry_read {
    ($($storage:ty),+ $(,)?) => {$(
        impl<'a> GeometryRead<'a> for Geometry<$storage> {
            type GeometryReader = GeometryReader<'a, $storage>;

            fn bind_geometry(
                field: &'a IrField,
                column: &'a IrColumn,
            ) -> Result<Self::GeometryReader> {
                Ok(GeometryReader::new(BytesReader::bind_geospatial(
                    field,
                    column,
                    GeospatialKind::Geometry,
                )?))
            }
        }

        impl<'a> ParquetValueRead<'a> for Geometry<$storage> {
            type Reader = GeometryReader<'a, $storage>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                Self::bind_with_metadata(field, column, BindMetadata::None)
            }

            fn bind_with_metadata(
                field: &'a IrField,
                column: &'a IrColumn,
                metadata: BindMetadata<'_>,
            ) -> Result<Self::Reader> {
                check_expected_type_with_metadata(
                    field.name(),
                    &Self::data_type(),
                    field.data_type(),
                    metadata,
                )?;
                <Self as GeometryRead<'a>>::bind_geometry(field, column)
            }
        }
    )+};
}

macro_rules! impl_geography_read {
    ($($storage:ty),+ $(,)?) => {$(
        impl<'a> GeographyRead<'a> for Geography<$storage> {
            type GeographyReader = GeographyReader<'a, $storage>;

            fn bind_geography(
                field: &'a IrField,
                column: &'a IrColumn,
            ) -> Result<Self::GeographyReader> {
                Ok(GeographyReader::new(BytesReader::bind_geospatial(
                    field,
                    column,
                    GeospatialKind::Geography,
                )?))
            }
        }

        impl<'a> ParquetValueRead<'a> for Geography<$storage> {
            type Reader = GeographyReader<'a, $storage>;

            fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
                Self::bind_with_metadata(field, column, BindMetadata::None)
            }

            fn bind_with_metadata(
                field: &'a IrField,
                column: &'a IrColumn,
                metadata: BindMetadata<'_>,
            ) -> Result<Self::Reader> {
                check_expected_type_with_metadata(
                    field.name(),
                    &Self::data_type(),
                    field.data_type(),
                    metadata,
                )?;
                <Self as GeographyRead<'a>>::bind_geography(field, column)
            }
        }
    )+};
}

impl_geometry_read!(Vec<u8>, &'a [u8], Bytes);
impl_geography_read!(Vec<u8>, &'a [u8], Bytes);
