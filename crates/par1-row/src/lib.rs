//! Map Rust structs to Parquet columns and build typed filters.
//!
//! Use the `par1` crate with `full` for file I/O and derive macros. If you
//! depend directly on `par1-row`, the default build supports schema mapping,
//! conversion to and from [`IrBatch`], and typed filters. Enable `reader`
//! or `writer` for file I/O and `derive` to generate trait implementations.
//!
//! # Quick start
//!
//! This example uses `reader`, `writer`, and `derive`. The `crate` attribute
//! tells the derive macro to use `par1_row` directly.
//!
//! ```
//! # #[cfg(all(feature = "reader", feature = "writer", feature = "derive"))]
//! # fn main() -> par1_row::Result<()> {
//! use par1_row::{ParquetRow, read_from_bytes, write_to_bytes};
//!
//! #[derive(Debug, PartialEq, ParquetRow)]
//! #[parquet(crate = "par1_row")]
//! struct User {
//!     id: i64,
//!     name: String,
//!     active: Option<bool>,
//! }
//!
//! let rows = vec![
//!     User { id: 1, name: "Ada".into(), active: Some(true) },
//!     User { id: 2, name: "Lin".into(), active: None },
//! ];
//! let bytes = write_to_bytes(&rows)?;
//! let back: Vec<User> = read_from_bytes(bytes)?;
//! assert_eq!(back, rows);
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "reader", feature = "writer", feature = "derive")))]
//! # fn main() {}
//! ```
//!
//! # Mapping to `IrColumn` and `IrBatch`
//!
//! Each row type describes a schema. A batch of rows maps to an [`IrBatch`],
//! with one [`IrColumn`] per field. A scalar such as `i64` can represent a
//! field, while a named struct can represent a row or a nested field.
//! Each level has separate traits for schema, writing, and reading.
//!
//! - Value to [`IrColumn`]: [`ParquetType`], [`ParquetValueWrite`], and
//!   [`ParquetValueRead`] (plus [`ParquetListElement`] to separate `Vec<u8>`
//!   bytes from `Vec<T>` lists).
//! - Struct to [`IrBatch`]: [`ParquetSchema`](trait@ParquetSchema),
//!   [`ParquetWrite`](trait@ParquetWrite), and
//!   [`ParquetRead`](trait@ParquetRead).
//!
//! # Type mapping
//!
//! | Rust type | Default IR / Parquet type | Notes |
//! | --- | --- | --- |
//! | `bool` | `Boolean` | Packed LSB-first bitmap |
//! | `i8`, `i16`, `i32`, `i64` | `Int8`, `Int16`, `Int32`, `Int64` | `i32`/`i64` also read temporal and scale-`0` decimal columns (or scaled via `#[parquet(decimal(p, s))]`) |
//! | `u8`, `u16`, `u32`, `u64` | `UInt8`, `UInt16`, `UInt32`, `UInt64` | `u16` also reads/writes `Float16` (`#[parquet(float16)]`) |
//! | `f32`, `f64` | `Float32`, `Float64` | IEEE 754 single/double |
//! | `i128` | `Decimal128(38, 0)` | Validates `\|v\| < 10^p`; override with `#[parquet(decimal(p, s))]` |
//! | `String`, `&str` | `Utf8` | Reads `Utf8`, `LargeUtf8`, `Utf8View`, `Dict` |
//! | `Vec<u8>`, `&[u8]`, `bytes::Bytes` | `Binary` | Raw bytes, not `List(UInt8)`; also reads raw WKB from `Geometry`/`Geography`, or annotate with `#[parquet(geometry)]` / `#[parquet(geography)]` |
//! | [`Geometry<T>`], [`Geography<T>`] | `Geometry`, `Geography` | Planar or geodesic WKB bytes (`T` in `Vec<u8>`, `&[u8]`, `bytes::Bytes`); default CRS `OGC:CRS84`, `SPHERICAL` edges |
//! | `[u8; N]` | `FixedSizeBinary(N)` | `[u8; 16]` + `#[parquet(uuid)]` maps to `Uuid` |
//! | `Option<T>` | Nullable `T` | Sets `NULLABLE = true` |
//! | `Vec<T>`, `&[T]` (`T: ParquetListElement`) | `List(T)` | Read lists into `Vec<T>`. Borrowed slices support writing only. |
//! | `BTreeMap<K, V>` | `Map(K, V)` (`keys_sorted = true`) | `K` must be non-nullable (checked at compile time) |
//! | `HashMap<K, V, S>` | `Map(K, V)` (`keys_sorted = false`) | `K` must be non-nullable (checked at compile time) |
//! | `uuid::Uuid` (`uuid` feature) | `Uuid` | Strict `IrType::Uuid` check on read |
//! | `jiff::civil::Date`, `chrono::NaiveDate` | `Date32` | Requires `jiff` or `chrono` feature |
//! | `jiff::civil::Time`, `chrono::NaiveTime` | `Time64(Nanosecond)` | Timezone-naive; override with `time_ms`/`time_us`/`time_ns` |
//! | `jiff::civil::DateTime`, `chrono::NaiveDateTime` | `Timestamp(Microsecond, None)` | Timezone-naive; override unit with `timestamp_*` |
//! | `jiff::Timestamp`, `chrono::DateTime<chrono::Utc>` | `Timestamp(Microsecond, Some("UTC"))` | UTC-adjusted; override with `timestamp_*`, `tz` |
//! | Derived named struct | `Struct(...)` | Top-level record or nested field |
//! | Derived `#[parquet(transparent)]` tuple struct | Inner type's `IrType` | Field value type reusing inner column layout |
//! | Derived unit enum | `Utf8` | Variant names serialized as strings |
//!
//! # Batch execution
//!
//! When writing, a [`RowBatchBuilder`] accumulates rows into one
//! [`ColumnBuilder`] per field and resets after emitting each batch. Writing a
//! slice fills one column at a time for cache locality.
//!
//! When reading, [`ParquetRead::bind_batch`] performs column lookup, type
//! validation, and physical layout dispatch once per batch, leaving the
//! per-row loop to index directly into slices and validity masks. Because the
//! read trait carries the batch lifetime `'a`, the same interface covers both
//! owned structs that outlive a batch and zero-copy views that borrow directly
//! from it via [`iter_batch`].
//!
//! # Typed filters
//!
//! Pushdown filters are built from the struct type so column names and literal
//! types are checked at compile time.
//!
//! The predicate types live in `par1_ir::pred` and are re-exported from both
//! [`pred`] and `par1_reader`. Derived structs expose `T::cols()`, returning a
//! typed [`Col`] handle for each scalar field and an [`OpaqueCol`] for
//! repeated columns where single-leaf filters do not apply.
//!
//! Built-in field builders and readers live in [`mod@column`]. Enable the
//! `derive` feature to generate implementations automatically; when depending
//! on `par1-row` directly without `par1`, add `#[parquet(crate = "par1_row")]`.
//!
//! # Feature flags
//!
//! No features are enabled by default (`default = []`):
//!
//! - `reader`: enables the `reader` module (`RowReader`, `AsyncRowReader`,
//!   `read_file`, `read_from_bytes`, `resolve_columns`, and the `reader*` /
//!   `async_reader*` methods on [`ParquetRowView`]).
//! - `writer`: enables the `writer` module (`RowWriter`, `AsyncRowWriter`,
//!   `write_file`, `write_to_vec`, `write_to_bytes`, `write_options`).
//! - `derive` re-exports the `ParquetRow`, `ParquetRead`, `ParquetWrite`,
//!   and `ParquetSchema` derive macros from `par1-derive`. Choose one per type.
//! - `uuid`: enables `uuid::Uuid` mapping (`IrType::Uuid`), codecs, and typed
//!   predicates.
//! - `jiff`: enables `jiff` date, time, civil datetime, and UTC timestamp
//!   mapping and predicates.
//! - `chrono`: enables `chrono` naive date/time/datetime and `DateTime<Utc>`
//!   mapping and predicates.
//!
//! Standalone `par1-row` does not expose compression codec features directly.
//! To read or write compressed Parquet files, enable codec features on
//! `par1-reader` and `par1-writer`, or depend on the `par1` facade (for
//! example with `features = ["full"]`).

#![forbid(unsafe_code)]

mod cols;
pub mod column;
#[cfg(feature = "reader")]
pub mod reader;
#[cfg(feature = "writer")]
pub mod writer;

use std::sync::Arc;

use par1_format::types::{Compression, EdgeInterpolationAlgorithm, Encoding};
use par1_ir::schema::{IrField, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY, TimeUnit};
use par1_ir::{IrBatch, IrColumn};

pub use cols::{
    BytesColType, Col, GeospatialCol, IntoColScalar, OpaqueCol, ParquetEnumStr, ParquetFieldCol,
};
pub use column::{
    Geography, GeographyRead, GeographyTarget, Geometry, GeometryRead, GeometryTarget,
};
#[cfg(feature = "derive")]
pub use par1_derive::{ParquetRead, ParquetRow, ParquetSchema, ParquetWrite};
pub use par1_format::F16;
pub use par1_format::errors::{ParquetError, Result};
pub use par1_format::geospatial::BoundingBox;
pub use par1_ir::pred;
pub use par1_ir::pred::{
    Collation, ColumnPredicate, ColumnSelector, ColumnStep, FilterExpr, FloatComparison,
    PredicateSemantics, ScalarValue, ValuePredicate, col, row_group_index, row_number,
};
#[cfg(feature = "reader")]
pub use reader::{AsyncRowReader, RowReader, read_file, read_from_bytes, resolve_columns};
#[cfg(feature = "writer")]
pub use writer::{
    AsyncRowWriter, RowWriter, write_file, write_options, write_to_bytes, write_to_vec,
};

/// Internal re-exports and delegating adapters consumed by code generated by
/// `par1-derive` so derived types work identically via `::par1::row` and
/// `par1_row`.
#[doc(hidden)]
pub mod __rt {
    use std::collections::BTreeMap;
    use std::marker::PhantomData;
    use std::sync::Arc;

    pub use par1_format as format;
    pub use par1_format::F16;
    pub use par1_format::errors::{ParquetError, Result};
    use par1_format::metadata::KeyValue;
    pub use par1_ir as ir;
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use par1_ir::{BitSlice, IrBatch, IrColumn, IrData};

    use crate::column::readers::{mask_is_null, out_of_bounds, unexpected_null};
    use crate::{ColumnBuilder, ColumnReader, ParquetSchema, ParquetValueRead, RowBatchBuilder};

    /// File- or batch-level key-value metadata used to resolve `projjson:<key>`
    /// CRS references during per-batch reader binding.
    #[derive(Debug, Clone, Copy, Default)]
    pub enum BindMetadata<'a> {
        /// No external key-value metadata is available.
        #[default]
        None,
        /// Parquet file footer `key_value_metadata`.
        KeyValues(&'a [KeyValue]),
        /// Schema metadata map attached to an [`IrBatch`].
        Map(&'a BTreeMap<String, String>),
    }

    impl<'a> BindMetadata<'a> {
        /// Resolves `key` to its string value using Parquet's last-non-null
        /// lookup semantics for file footer metadata.
        #[must_use]
        pub fn lookup(self, key: &str) -> Option<&'a str> {
            match self {
                Self::None => None,
                Self::KeyValues(kvs) => par1_ir::geospatial::crs::lookup_kv(Some(kvs), key),
                Self::Map(map) => map.get(key).map(String::as_str),
            }
        }
    }

    /// Maps values of type `T` into a wrapped [`ColumnBuilder`] `B`.
    pub trait MapWrite<B, T: ?Sized> {
        /// Element type accepted by `B` for delegating non-`push` methods.
        type Inner: ?Sized;

        /// Encodes `value` into `inner`.
        fn push(inner: &mut B, value: &T) -> Result<()>;
    }

    /// Delegating [`ColumnBuilder`] forwarding storage to `B` and mapping
    /// pushes via `M`.
    pub struct MapBuilder<B, M> {
        inner: B,
        _mapper: PhantomData<fn() -> M>,
    }

    impl<B: Default, M> Default for MapBuilder<B, M> {
        #[inline]
        fn default() -> Self {
            Self {
                inner: B::default(),
                _mapper: PhantomData,
            }
        }
    }

    impl<B, M, T> ColumnBuilder<T> for MapBuilder<B, M>
    where
        T: ?Sized,
        M: MapWrite<B, T>,
        B: ColumnBuilder<M::Inner>,
    {
        #[inline]
        fn reserve(&mut self, additional: usize) {
            <B as ColumnBuilder<M::Inner>>::reserve(&mut self.inner, additional);
        }

        #[inline]
        fn push(&mut self, value: &T) -> Result<()> {
            let prev = <B as ColumnBuilder<M::Inner>>::len(&self.inner);
            if let Err(err) = M::push(&mut self.inner, value) {
                <B as ColumnBuilder<M::Inner>>::truncate(&mut self.inner, prev);
                return Err(err);
            }
            Ok(())
        }

        #[inline]
        fn push_null_slot(&mut self) {
            <B as ColumnBuilder<M::Inner>>::push_null_slot(&mut self.inner);
        }

        #[inline]
        fn len(&self) -> usize {
            <B as ColumnBuilder<M::Inner>>::len(&self.inner)
        }

        #[inline]
        fn truncate(&mut self, len: usize) {
            <B as ColumnBuilder<M::Inner>>::truncate(&mut self.inner, len);
        }

        fn finish(&mut self) -> Result<IrColumn> {
            <B as ColumnBuilder<M::Inner>>::finish(&mut self.inner)
        }
    }

    /// Maps decoded inner column values of type [`Self::Inner`] into `Self`.
    pub trait MapRead<'a>: Sized {
        /// Element type decoded by the wrapped [`ColumnReader`].
        type Inner: ParquetValueRead<'a>;

        /// Converts one non-null decoded inner value into `Self`.
        fn map_read(value: Self::Inner) -> Result<Self>;
    }

    /// Delegating [`ColumnReader`] forwarding length and null queries to `R`
    /// and mapping reads via `M`.
    pub struct MapReader<R, M> {
        inner: R,
        _mapper: PhantomData<fn() -> M>,
    }

    impl<R, M> MapReader<R, M> {
        /// Wraps an already-bound inner column reader.
        #[inline]
        pub const fn new(inner: R) -> Self {
            Self {
                inner,
                _mapper: PhantomData,
            }
        }
    }

    /// Binds `M::Inner` and wraps its reader in [`MapReader`].
    pub fn bind_map_reader<'a, M: MapRead<'a>>(
        field: &'a IrField,
        column: &'a IrColumn,
    ) -> Result<MapReader<<M::Inner as ParquetValueRead<'a>>::Reader, M>> {
        bind_map_reader_with_metadata::<M>(field, column, BindMetadata::None)
    }

    /// Binds `M::Inner` with `metadata` and wraps its reader in [`MapReader`].
    pub fn bind_map_reader_with_metadata<'a, M: MapRead<'a>>(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: BindMetadata<'_>,
    ) -> Result<MapReader<<M::Inner as ParquetValueRead<'a>>::Reader, M>> {
        M::Inner::bind_with_metadata(field, column, metadata).map(MapReader::new)
    }

    impl<'a, R, M> ColumnReader<'a, M> for MapReader<R, M>
    where
        M: MapRead<'a>,
        R: ColumnReader<'a, M::Inner>,
    {
        #[inline]
        fn len(&self) -> usize {
            <R as ColumnReader<'a, M::Inner>>::len(&self.inner)
        }

        #[inline]
        fn is_null(&self, index: usize) -> bool {
            <R as ColumnReader<'a, M::Inner>>::is_null(&self.inner, index)
        }

        #[inline]
        fn read(&self, index: usize) -> Result<M> {
            M::map_read(<R as ColumnReader<'a, M::Inner>>::read(&self.inner, index)?)
        }
    }

    /// Columnar struct builder interface implemented by derived structs.
    pub trait StructBuilder<T>: ColumnBuilder<T> + Default + Send {
        /// Appends a slice of rows column by column.
        fn push_slice(&mut self, rows: &[T]) -> Result<()>;

        /// Finalizes buffered columns and returns `(columns, row_count)`.
        fn finish_columns(&mut self) -> Result<(Vec<IrColumn>, usize)>;
    }

    /// Generic [`RowBatchBuilder`] pairing a cached [`IrSchema`] with a derived
    /// [`StructBuilder`].
    pub struct StructBatchBuilder<B> {
        schema: Arc<IrSchema>,
        inner: B,
    }

    impl<B> StructBatchBuilder<B> {
        /// Allocates a batch builder for `T` pre-sized for `capacity` rows.
        pub fn new<T: ParquetSchema>(capacity: usize) -> Self
        where
            B: StructBuilder<T>,
        {
            let mut inner = B::default();
            <B as ColumnBuilder<T>>::reserve(&mut inner, capacity);
            Self {
                schema: Arc::new(T::schema()),
                inner,
            }
        }
    }

    impl<T, B: StructBuilder<T>> RowBatchBuilder<T> for StructBatchBuilder<B> {
        #[inline]
        fn push(&mut self, row: &T) -> Result<()> {
            self.inner.push(row)
        }

        #[inline]
        fn push_slice(&mut self, rows: &[T]) -> Result<()> {
            self.inner.push_slice(rows)
        }

        #[inline]
        fn len(&self) -> usize {
            self.inner.len()
        }

        #[inline]
        fn truncate(&mut self, len: usize) {
            self.inner.truncate(len);
        }

        fn finish_columns(&mut self) -> Result<(Vec<IrColumn>, usize)> {
            self.inner.finish_columns()
        }

        fn finish(&mut self) -> Result<IrBatch> {
            let (cols, len) = self.inner.finish_columns()?;
            Ok(IrBatch::try_new(Arc::clone(&self.schema), cols, len)?)
        }
    }

    /// Per-batch struct reader interface implemented by derived structs.
    pub trait StructReader<'a, T>: Sized {
        /// Binds child field readers against parallel fields and columns.
        fn bind_parts(fields: &'a [IrField], cols: &'a [IrColumn], len: usize) -> Result<Self>;

        /// Binds child field readers against parallel fields and columns using
        /// `metadata` to resolve `projjson:<key>` CRS references.
        fn bind_parts_with_metadata(
            fields: &'a [IrField],
            cols: &'a [IrColumn],
            len: usize,
            metadata: BindMetadata<'_>,
        ) -> Result<Self> {
            let _ = metadata;
            Self::bind_parts(fields, cols, len)
        }

        /// Reads row `row` without repeating outer bounds checks.
        fn read_at(&self, row: usize) -> Result<T>;
    }

    /// Generic nested `Struct` [`ColumnReader`] delegating row assembly to a
    /// derived [`StructReader`].
    pub struct StructColumnReader<'a, R> {
        name: &'a str,
        offset: usize,
        len: usize,
        nulls: Option<BitSlice<'a>>,
        inner: R,
    }

    impl<'a, R> StructColumnReader<'a, R> {
        /// Binds a nested `Struct` column using `R`.
        pub fn bind<T>(field: &'a IrField, column: &'a IrColumn) -> Result<Self>
        where
            R: StructReader<'a, T>,
        {
            Self::bind_with_metadata::<T>(field, column, BindMetadata::None)
        }

        /// Binds a nested `Struct` column using `R` and file/batch `metadata`.
        pub fn bind_with_metadata<T>(
            field: &'a IrField,
            column: &'a IrColumn,
            metadata: BindMetadata<'_>,
        ) -> Result<Self>
        where
            R: StructReader<'a, T>,
        {
            let (
                IrType::Struct(child_fields),
                IrData::Struct {
                    fields: child_cols, ..
                },
            ) = (field.data_type(), column.data())
            else {
                return Err(ParquetError::invalid_input(format!(
                    "column {:?}: expected Struct column, found {}",
                    field.name(),
                    field.data_type()
                )));
            };
            if child_fields.len() != child_cols.len() {
                return Err(ParquetError::invalid_input(format!(
                    "column {:?}: struct field count {} does not match child column count {}",
                    field.name(),
                    child_fields.len(),
                    child_cols.len()
                )));
            }
            Ok(Self {
                name: field.name(),
                offset: column.offset(),
                len: column.len(),
                nulls: column.mask(),
                inner: R::bind_parts_with_metadata(
                    child_fields,
                    child_cols,
                    column.len(),
                    metadata,
                )?,
            })
        }
    }

    impl<'a, T, R: StructReader<'a, T>> ColumnReader<'a, T> for StructColumnReader<'a, R> {
        #[inline]
        fn len(&self) -> usize {
            self.len
        }

        #[inline]
        fn is_null(&self, index: usize) -> bool {
            mask_is_null(self.nulls, index)
        }

        #[inline]
        fn read(&self, index: usize) -> Result<T> {
            if index >= self.len {
                return Err(out_of_bounds(self.name, index, self.len));
            }
            if self.is_null(index) {
                return Err(unexpected_null(self.name, index));
            }
            self.inner.read_at(self.offset + index)
        }
    }
}

/// Default number of rows staged per flush before shredding columns into
/// Parquet leaf buffers in typed row writers (`RowWriter` and
/// `AsyncRowWriter`).
pub const DEFAULT_ROW_BATCH_SIZE: usize = 8192;

/// Static Parquet field metadata for a Rust column value type.
///
/// Implemented for built-in primitives, strings, byte slices, fixed-width byte
/// arrays, `Option<T>`, lists, maps, optional `uuid`/`jiff`/`chrono` types,
/// and derived structs, transparent newtypes, and unit enums.
///
/// `Option<T>` sets [`Self::NULLABLE`] to `true` and forwards
/// [`Self::data_type`], [`Self::collect_fields`], and
/// [`Self::collect_column_settings`] to `T`. Derived named structs override
/// the collection hooks so nested partial structs project only their declared
/// sub-fields and nested storage attributes keep their full column paths.
pub trait ParquetType {
    /// Whether this Rust type permits NULL values (`true` for `Option<T>`).
    const NULLABLE: bool = false;

    /// Logical IR data type for a column storing values of this type.
    fn data_type() -> IrType;

    /// Builds an IR [`IrField`] named `name` with [`Self::data_type`] and
    /// [`Self::NULLABLE`].
    fn field(name: impl Into<String>) -> IrField {
        IrField::new(name, Self::data_type(), Self::NULLABLE)
    }

    /// Appends leaf or subtree projection fields rooted at `prefix` to `out`.
    ///
    /// Primitive, byte, list, and map types emit a single [`RowField`] for
    /// `prefix` itself. Derived structs override this to recurse into child
    /// fields so partial nested structs project only the declared sub-fields
    /// while preserving each ancestor's `name`, `field_id`, and `has_default`.
    fn collect_fields(prefix: &[RowFieldStep], out: &mut Vec<RowField>) {
        out.push(RowField {
            steps: prefix.to_vec(),
        });
    }

    /// Appends per-column writer settings rooted at `prefix` to `out`.
    ///
    /// Derived structs override this so nested field attributes are applied to
    /// their full Parquet column paths.
    fn collect_column_settings(prefix: &[&str], out: &mut Vec<ColumnSetting>) {
        let _ = (prefix, out);
    }
}

/// Marker trait distinguishing `Vec<T>` (`LIST<T>`) from `Vec<u8>` (`BINARY`).
///
/// Implemented for every built-in Parquet value type except `u8`, and
/// automatically derived for named structs, `#[parquet(transparent)]`
/// newtypes, and unit enums. As a result:
/// - `Vec<u8>`, `&[u8]`, and `bytes::Bytes` map to `IrType::Binary`.
/// - `Vec<Vec<u8>>` and `Vec<bytes::Bytes>` map to `IrType::List(Binary)`.
/// - `Vec<Option<u8>>` maps to `IrType::List(Option<UInt8>)`.
/// - `Vec<i32>`, `Vec<String>`, `Vec<MyStruct>`, and `Vec<MyNewtype>` map to
///   `IrType::List`.
pub trait ParquetListElement: ParquetType {}

/// One segment along a [`RowField`] projection path from the root schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowFieldStep {
    /// Parquet field name at this nesting level.
    pub name: String,
    /// Optional Parquet `field_id` (`#[parquet(field_id = ...)]`) at this level.
    pub field_id: Option<i32>,
    /// Whether this field may be absent from the file (`#[parquet(default)]`).
    pub has_default: bool,
}

/// One field or subtree requested when resolving a struct's read projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowField {
    /// Ordered path steps from the root schema to this field or subtree,
    /// preserving each level's name, optional `field_id`, and default flag.
    pub steps: Vec<RowFieldStep>,
}

impl RowField {
    /// Parquet column path segment names from the root schema.
    #[must_use]
    pub fn path(&self) -> Vec<&str> {
        self.steps.iter().map(|step| step.name.as_str()).collect()
    }

    /// Optional Parquet `field_id` on the innermost step, if any.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        let step = self.steps.last()?;
        step.field_id
    }

    /// Whether any step along this path carries `#[parquet(default)]`.
    #[must_use]
    pub fn has_default(&self) -> bool {
        self.steps.iter().any(|step| step.has_default)
    }
}

/// Statistics level declared on a struct field via `#[parquet(stats = "...")]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsMode {
    /// Do not write statistics for this column.
    None,
    /// Write column-chunk statistics only.
    Chunk,
    /// Write column-chunk statistics and page-level Column Indexes.
    Page,
}

/// Bloom filter parameters declared via `#[parquet(bloom(...))]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomSetting {
    /// Optional target false-positive probability.
    pub fpp: Option<f64>,
    /// Optional expected number of distinct values.
    pub ndv: Option<u64>,
}

/// Per-column writer settings declared via field-level `#[parquet(...)]`
/// attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSetting {
    /// Parquet column path segments from the root schema.
    pub path: Vec<String>,
    /// Optional compression override.
    pub compression: Option<Compression>,
    /// Optional fallback encoding override.
    pub encoding: Option<Encoding>,
    /// Optional dictionary enable/disable override.
    pub dictionary: Option<bool>,
    /// Optional bloom filter setting.
    pub bloom: Option<BloomSetting>,
    /// Optional statistics level override.
    pub stats: Option<StatsMode>,
}

/// Sorting column configuration declared via `#[parquet(sort_by(...))]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortColumn {
    /// Parquet column path segments identifying the leaf column.
    pub path: &'static [&'static str],
    /// Whether values are sorted in descending order.
    pub descending: bool,
    /// Whether NULL values precede non-NULL values.
    pub nulls_first: bool,
}

/// Static schema, projection, and writer configuration metadata for a
/// top-level row struct.
///
/// Typically derived via `#[derive(ParquetSchema)]` (or `ParquetRow`,
/// `ParquetRead`, `ParquetWrite`) on a named struct. Drives schema creation
/// when writing, automatic column selection when reading (`resolve_columns`), and
/// default [`ColumnSetting`] / [`SortColumn`] population in `write_options`.
pub trait ParquetSchema {
    /// Logical IR schema containing every non-skipped field in declaration
    /// order.
    fn schema() -> IrSchema;

    /// Collects projected fields for every non-skipped struct field.
    fn fields() -> Vec<RowField>;

    /// Collects per-column writer settings declared on fields (including nested
    /// derived structs).
    fn column_settings() -> Vec<ColumnSetting> {
        Vec::new()
    }

    /// Sorting columns declared on the container (`#[parquet(sort_by(...))]`).
    fn sort_columns() -> &'static [SortColumn] {
        &[]
    }
}

/// Columnar write accumulator for values of type `T`.
///
/// Accumulates values into column buffers for a single field. Outer
/// [`column::OptionBuilder`] calls [`Self::push_null_slot`] for `None` entries
/// to keep child buffers aligned with the validity bitmap, and
/// [`Self::finish`] returns the built [`IrColumn`] while resetting the builder
/// for reuse. Variable-width, list, and map builders return
/// [`ParquetError::invalid_input`] if accumulated byte or element offsets
/// exceed `i32::MAX`.
pub trait ColumnBuilder<T: ?Sized> {
    /// Reserves capacity for `additional` entries.
    fn reserve(&mut self, additional: usize);

    /// Appends one value.
    ///
    /// On error, the builder rolls back any partial writes from this call so
    /// previously buffered entries remain intact and aligned.
    fn push(&mut self, value: &T) -> Result<()>;

    /// Appends one placeholder slot for an enclosing NULL `Option<T>`.
    fn push_null_slot(&mut self);

    /// Number of entries appended since the last [`Self::finish`].
    fn len(&self) -> usize;

    /// Whether no entries have been appended.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Truncates buffered entries down to `len`, discarding any entries past
    /// `len` without disturbing earlier entries.
    ///
    /// A `len` greater than or equal to [`Self::len`] is a no-op. Composite
    /// builders call this on error paths to roll back partial writes.
    fn truncate(&mut self, len: usize);

    /// Finalizes accumulated entries into an [`IrColumn`] and resets internal
    /// state for reuse.
    fn finish(&mut self) -> Result<IrColumn>;
}

/// Associates a Rust value type with its default [`ColumnBuilder`].
pub trait ParquetValueWrite: ParquetType {
    /// Columnar builder producing an [`IrColumn`] for this type.
    type Builder: ColumnBuilder<Self> + Default + Send;

    /// Creates a builder pre-sized for `capacity` entries.
    fn new_builder(capacity: usize) -> Self::Builder {
        let mut builder = Self::Builder::default();
        builder.reserve(capacity);
        builder
    }
}

/// Reusable columnar batch accumulator for a row struct `T`.
///
/// Buffers rows into one [`ColumnBuilder`] per non-skipped field. Calling
/// [`Self::finish`] emits a self-contained [`IrBatch`] and resets internal
/// buffers; typed row writers call [`Self::finish_columns`] to shred column
/// buffers directly into Parquet leaf payloads without constructing an
/// intermediate [`IrBatch`].
pub trait RowBatchBuilder<T: ?Sized>: Send {
    /// Appends one row.
    ///
    /// On error, the builder rolls back any partial field writes from this
    /// row so previously buffered rows remain intact.
    fn push(&mut self, row: &T) -> Result<()>;

    /// Appends a slice of rows. Derived implementations iterate column by
    /// column for cache locality.
    ///
    /// On error, the builder rolls back every row from `rows` so previously
    /// buffered rows remain intact.
    fn push_slice(&mut self, rows: &[T]) -> Result<()>
    where
        T: Sized,
    {
        let prev_len = self.len();
        for row in rows {
            if let Err(err) = self.push(row) {
                self.truncate(prev_len);
                return Err(err);
            }
        }
        Ok(())
    }

    /// Number of rows buffered since the last [`Self::finish`].
    fn len(&self) -> usize;

    /// Whether no rows are buffered.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Truncates buffered rows down to `len`, discarding any rows past `len`
    /// across every column without disturbing earlier rows.
    ///
    /// A `len` greater than or equal to [`Self::len`] is a no-op.
    fn truncate(&mut self, len: usize);

    /// Finalizes buffered rows into an [`IrBatch`] and resets internal state
    /// for the next batch.
    fn finish(&mut self) -> Result<IrBatch>;

    /// Finalizes buffered rows into standalone column buffers and the row count
    /// without constructing an intermediate [`IrBatch`].
    fn finish_columns(&mut self) -> Result<(Vec<IrColumn>, usize)> {
        let (_, columns, rows) = self.finish()?.into_parts();
        Ok((columns, rows))
    }
}

/// Encodes row structs into columnar [`IrBatch`]es or typed Parquet writers.
///
/// Pairs a [`ParquetSchema`](trait@ParquetSchema) record type with a reusable
/// [`RowBatchBuilder`] (`Self::BatchBuilder`). Use [`Self::to_batch`] for
/// one-shot conversion to an [`IrBatch`], or pass `T` to `write_file`,
/// `write_to_bytes`, `RowWriter`, or `AsyncRowWriter` (with the `writer`
/// feature).
pub trait ParquetWrite: ParquetSchema {
    /// Reusable per-column accumulator for batches of `Self`.
    type BatchBuilder: RowBatchBuilder<Self>;

    /// Creates a batch builder pre-sized for `capacity` rows.
    fn new_batch_builder(capacity: usize) -> Self::BatchBuilder;

    /// Encodes `rows` directly into a single [`IrBatch`].
    fn to_batch(rows: &[Self]) -> Result<IrBatch>
    where
        Self: Sized,
    {
        let mut builder = Self::new_batch_builder(rows.len());
        builder.push_slice(rows)?;
        builder.finish()
    }
}

/// Per-batch bound column reader yielding values of type `T`.
///
/// Created once per decoded [`IrBatch`] via [`ParquetValueRead::bind`] so type
/// checks, physical layout dispatch, dictionary unwrapping, and window slicing
/// happen outside the per-row loop.
pub trait ColumnReader<'a, T> {
    /// Number of logical rows in the bound column.
    fn len(&self) -> usize;

    /// Whether the bound column has no rows.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether row `index` is NULL.
    fn is_null(&self, index: usize) -> bool;

    /// Reads row `index`.
    ///
    /// Fails with [`ParquetError::invalid_input`] on out-of-bounds `index`, an
    /// unexpected NULL for a non-optional `T`, narrowing decimal overflow, a
    /// temporal value outside `T`'s representable range, or an unknown unit
    /// enum variant.
    fn read(&self, index: usize) -> Result<T>;
}

/// Associates a Rust value type with its per-batch [`ColumnReader`].
///
/// Owned types implement `for<'a> ParquetValueRead<'a>`. Zero-copy borrowed
/// types (`&'a str`, `&'a [u8]`, borrowed structs) bind directly to the batch
/// lifetime `'a`.
pub trait ParquetValueRead<'a>: Sized {
    /// Per-batch bound reader.
    type Reader: ColumnReader<'a, Self>;

    /// Binds `column` (described by `field`) once for a batch.
    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader>;

    /// Binds `column` once for a batch using `metadata` to resolve
    /// `projjson:<key>` CRS references on geospatial columns.
    #[doc(hidden)]
    fn bind_with_metadata(
        field: &'a IrField,
        column: &'a IrColumn,
        metadata: __rt::BindMetadata<'_>,
    ) -> Result<Self::Reader> {
        let _ = metadata;
        Self::bind(field, column)
    }
}

/// Per-batch bound row reader yielding values of type `T`.
///
/// Produced by [`ParquetRead::bind_batch`]. Holds bound [`ColumnReader`]s for
/// every active field so [`Self::read_row`] checks batch bounds and assembles
/// one `T` per row without repeating schema lookup.
pub trait RowBatchReader<'a, T> {
    /// Number of rows in the bound batch.
    fn len(&self) -> usize;

    /// Whether the bound batch is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decodes row `index`.
    fn read_row(&self, index: usize) -> Result<T>;
}

/// Decodes row structs from an [`IrBatch`] with per-batch column binding.
///
/// Owned row structs implement `for<'a> ParquetRead<'a>` and work with
/// `read_file`, `read_from_bytes`, `RowReader`, and `AsyncRowReader`.
/// Zero-copy borrowed views (`struct Row<'a> { s: &'a str }`) bind `'a` to the
/// borrowed [`IrBatch`] and are read through `RowReader::next_batch`,
/// `AsyncRowReader::next_batch`, or [`iter_batch`].
pub trait ParquetRead<'a>: ParquetSchema + Sized {
    /// Per-batch bound reader.
    type BatchReader: RowBatchReader<'a, Self>;

    /// Binds all required columns of `batch` once before reading rows.
    fn bind_batch(batch: &'a IrBatch) -> Result<Self::BatchReader>;

    /// Binds all required columns of `batch` using `metadata` to resolve
    /// `projjson:<key>` CRS references on geospatial columns.
    #[doc(hidden)]
    fn bind_batch_with_metadata(
        batch: &'a IrBatch,
        metadata: __rt::BindMetadata<'_>,
    ) -> Result<Self::BatchReader> {
        let _ = metadata;
        Self::bind_batch(batch)
    }
}

/// Iterator over the rows of a single bound [`IrBatch`].
///
/// Supports both owned types (`String`) and zero-copy borrowed structs
/// (`&'a str`, `&'a [u8]`) with zero per-row column lookup overhead.
pub struct BatchRows<'a, T: ParquetRead<'a>> {
    reader: T::BatchReader,
    index: usize,
    len: usize,
}

impl<'a, T: ParquetRead<'a>> std::fmt::Debug for BatchRows<'a, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchRows")
            .field("index", &self.index)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<'a, T: ParquetRead<'a>> Iterator for BatchRows<'a, T> {
    type Item = Result<T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            return None;
        }
        let idx = self.index;
        self.index += 1;
        Some(self.reader.read_row(idx))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.index;
        (rem, Some(rem))
    }
}

impl<'a, T: ParquetRead<'a>> BatchRows<'a, T> {
    /// Whether no unread rows remain in this batch.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index >= self.len
    }
}

impl<'a, T: ParquetRead<'a>> ExactSizeIterator for BatchRows<'a, T> {}
impl<'a, T: ParquetRead<'a>> std::iter::FusedIterator for BatchRows<'a, T> {}

/// Associates a derived or hand-implemented row type (owned or borrowing a
/// single lifetime) with its [`ParquetRead`](trait@ParquetRead) instantiation
/// over any batch lifetime `'a`.
///
/// Enables batch-lending readers (`RowReader::next_batch`,
/// `AsyncRowReader::next_batch`) to resolve a projection from `Self` once and
/// then borrow each decoded batch as `Self::View<'a>` while recycling batch
/// buffers between iterations. With the `reader` feature enabled, call
/// `MyRow::reader(source)`, `MyRow::reader_with(source, options)`, or their
/// async equivalents directly without turbofish annotations.
/// Automatically derived on named structs with `#[derive(ParquetRow)]` or
/// `#[derive(ParquetRead)]` (unless a `where` clause references the struct's
/// lifetime parameter directly).
pub trait ParquetRowView: ParquetSchema + Sized {
    /// Row representation borrowing directly from a batch with lifetime `'a`.
    type View<'a>: ParquetRead<'a>;

    /// Opens `source` synchronously with default options and automatic
    /// projection for `Self`.
    #[cfg(feature = "reader")]
    fn reader<R: par1_reader::ReadAt>(source: R) -> Result<RowReader<Self, R>> {
        RowReader::open(source)
    }

    /// Opens `source` synchronously with `options`, replacing any
    /// [`Columns`](par1_reader::Columns) set on `options` with
    /// [`resolve_columns::<Self>`](resolve_columns).
    #[cfg(feature = "reader")]
    fn reader_with<R: par1_reader::ReadAt>(
        source: R,
        options: par1_reader::ScanOptions,
    ) -> Result<RowReader<Self, R>> {
        RowReader::open_with(source, options)
    }

    /// Builds a synchronous [`RowReader`] from an already opened
    /// [`ParquetFile`](par1_reader::ParquetFile), replacing any
    /// [`Columns`](par1_reader::Columns) set on `options` with
    /// [`resolve_columns::<Self>`](resolve_columns).
    #[cfg(feature = "reader")]
    fn reader_from_file<R: par1_reader::ReadAt>(
        file: par1_reader::ParquetFile,
        source: R,
        options: par1_reader::ScanOptions,
    ) -> Result<RowReader<Self, R>> {
        RowReader::from_file(file, source, options)
    }

    /// Opens `source` asynchronously with default options and automatic
    /// projection for `Self`.
    #[cfg(feature = "reader")]
    fn async_reader<R: par1_reader::AsyncReadAt>(
        source: R,
    ) -> impl std::future::Future<Output = Result<AsyncRowReader<Self, R>>> + Send
    where
        Self: Send,
    {
        AsyncRowReader::open(source)
    }

    /// Opens `source` asynchronously with `options`, replacing any
    /// [`Columns`](par1_reader::Columns) set on `options` with
    /// [`resolve_columns::<Self>`](resolve_columns).
    #[cfg(feature = "reader")]
    fn async_reader_with<R: par1_reader::AsyncReadAt>(
        source: R,
        options: par1_reader::ScanOptions,
    ) -> impl std::future::Future<Output = Result<AsyncRowReader<Self, R>>> + Send
    where
        Self: Send,
    {
        AsyncRowReader::open_with(source, options)
    }

    /// Builds an asynchronous [`AsyncRowReader`] from an already opened
    /// [`ParquetFile`](par1_reader::ParquetFile), replacing any
    /// [`Columns`](par1_reader::Columns) set on `options` with
    /// [`resolve_columns::<Self>`](resolve_columns).
    #[cfg(feature = "reader")]
    fn async_reader_from_file<R: par1_reader::AsyncReadAt>(
        file: par1_reader::ParquetFile,
        source: R,
        options: par1_reader::ScanOptions,
    ) -> Result<AsyncRowReader<Self, R>> {
        AsyncRowReader::from_file(file, source, options)
    }
}

/// Binds `batch` once and returns an iterator over rows of type `T`.
///
/// Works for both owned and zero-copy borrowed `#[derive(ParquetRead)]`
/// structs. Resolves `"projjson:<key>"` geospatial CRS references against
/// `batch.schema().metadata()`; when a key is absent, the reference stays an
/// opaque CRS string (matching only the identical `"projjson:<key>"` string
/// and rejecting distinct references, inline PROJJSON, or CRS aliases).
pub fn iter_batch<'a, T: ParquetRead<'a>>(batch: &'a IrBatch) -> Result<BatchRows<'a, T>> {
    iter_batch_with_metadata(batch, __rt::BindMetadata::Map(batch.schema().metadata()))
}

#[cfg_attr(not(feature = "reader"), allow(dead_code))]
pub(crate) fn iter_batch_with_metadata<'a, T: ParquetRead<'a>>(
    batch: &'a IrBatch,
    metadata: __rt::BindMetadata<'_>,
) -> Result<BatchRows<'a, T>> {
    let reader = T::bind_batch_with_metadata(batch, metadata)?;
    let len = reader.len();
    Ok(BatchRows {
        reader,
        index: 0,
        len,
    })
}

/// Attaches a Parquet `field_id` metadata entry to `field`.
#[must_use]
pub fn field_with_id(mut field: IrField, field_id: i32) -> IrField {
    field
        .metadata_mut()
        .insert(PARQUET_FIELD_ID_META_KEY.to_string(), field_id.to_string());
    field
}

/// Compile-time check for `#[parquet(date)]` (`IrType::Date32`).
///
/// Implemented for `i32`, `jiff::civil::Date` (`jiff` feature),
/// `chrono::NaiveDate` (`chrono` feature), and their `Option` wrappers.
pub trait DateTarget: ParquetType {}
impl DateTarget for i32 {}
impl<T: DateTarget> DateTarget for Option<T> {}

/// Compile-time check and writer builder selector for `#[parquet(time_ms)]`
/// (`IrType::Time32(Millisecond)`).
///
/// Implemented for `i32`, `jiff::civil::Time` (`jiff` feature),
/// `chrono::NaiveTime` (`chrono` feature), and their `Option` wrappers.
pub trait Time32Target: ParquetType {
    /// Column builder writing values as `Time32(Millisecond)`.
    type MillisBuilder: ColumnBuilder<Self> + Default;
}

impl Time32Target for i32 {
    type MillisBuilder = column::PrimitiveBuilder<i32>;
}

impl<T: Time32Target> Time32Target for Option<T> {
    type MillisBuilder = column::OptionBuilder<T::MillisBuilder>;
}

/// Compile-time check and writer builder selector for `#[parquet(time_us)]`
/// and `#[parquet(time_ns)]` (`IrType::Time64`).
///
/// Implemented for `i64`, `jiff::civil::Time` (`jiff` feature),
/// `chrono::NaiveTime` (`chrono` feature), and their `Option` wrappers.
pub trait Time64Target: ParquetType {
    /// Column builder writing values as `Time64(Microsecond)`.
    type MicrosBuilder: ColumnBuilder<Self> + Default;

    /// Column builder writing values as `Time64(Nanosecond)`.
    type NanosBuilder: ColumnBuilder<Self> + Default;
}

impl Time64Target for i64 {
    type MicrosBuilder = column::PrimitiveBuilder<i64>;
    type NanosBuilder = column::PrimitiveBuilder<i64>;
}

impl<T: Time64Target> Time64Target for Option<T> {
    type MicrosBuilder = column::OptionBuilder<T::MicrosBuilder>;
    type NanosBuilder = column::OptionBuilder<T::NanosBuilder>;
}

/// Compile-time check and writer builder selector for
/// `#[parquet(timestamp_ms)]`, `#[parquet(timestamp_us)]`, and
/// `#[parquet(timestamp_ns)]` (`IrType::Timestamp`).
///
/// Implemented for `i64`, `jiff::civil::DateTime` and `jiff::Timestamp`
/// (`jiff` feature), `chrono::NaiveDateTime` and
/// `chrono::DateTime<chrono::Utc>` (`chrono` feature), and their `Option`
/// wrappers. Supplies [`Self::DEFAULT_TZ`] (`Some("UTC")` for UTC instant
/// types, `None` for `i64` and civil/naive types) when `tz` is omitted.
pub trait TimestampTarget: ParquetType {
    /// Default timezone metadata applied when `tz = "..."` is omitted.
    const DEFAULT_TZ: Option<&'static str> = None;

    /// Column builder writing values as `Timestamp(Millisecond, _)`.
    type MillisBuilder: ColumnBuilder<Self> + Default;

    /// Column builder writing values as `Timestamp(Microsecond, _)`.
    type MicrosBuilder: ColumnBuilder<Self> + Default;

    /// Column builder writing values as `Timestamp(Nanosecond, _)`.
    type NanosBuilder: ColumnBuilder<Self> + Default;
}

impl TimestampTarget for i64 {
    type MillisBuilder = column::PrimitiveBuilder<i64>;
    type MicrosBuilder = column::PrimitiveBuilder<i64>;
    type NanosBuilder = column::PrimitiveBuilder<i64>;
}

impl<T: TimestampTarget> TimestampTarget for Option<T> {
    const DEFAULT_TZ: Option<&'static str> = T::DEFAULT_TZ;
    type MillisBuilder = column::OptionBuilder<T::MillisBuilder>;
    type MicrosBuilder = column::OptionBuilder<T::MicrosBuilder>;
    type NanosBuilder = column::OptionBuilder<T::NanosBuilder>;
}

/// Compile-time gate allowing `tz = "..."` on
/// `#[parquet(timestamp_ms / us / ns)]`.
///
/// Implemented for `i64`, `jiff::Timestamp` (`jiff` feature),
/// `chrono::DateTime<chrono::Utc>` (`chrono` feature), and their `Option`
/// wrappers. Omitted for civil and naive datetime types so timezone metadata
/// cannot be attached to timezone-naive Rust values.
pub trait ZonedTimestampTarget: TimestampTarget {}
impl ZonedTimestampTarget for i64 {}
impl<T: ZonedTimestampTarget> ZonedTimestampTarget for Option<T> {}

/// Compile-time check for `#[parquet(uuid)]` (`IrType::Uuid`).
///
/// Implemented for `[u8; 16]`, `uuid::Uuid` (`uuid` feature), and their
/// `Option` wrappers.
pub trait UuidTarget: ParquetType {}
impl UuidTarget for [u8; 16] {}
impl<T: UuidTarget> UuidTarget for Option<T> {}

/// Per-batch strict `IrType::Uuid` reader binder used for fields annotated
/// with `#[parquet(uuid)]`.
///
/// Implemented for `[u8; 16]`, `uuid::Uuid` (`uuid` feature), and their
/// `Option` wrappers. Unlike plain `[u8; 16]` (`ParquetValueRead`), this trait
/// requires `IrType::Uuid` and rejects unannotated `FixedSizeBinary(16)`.
pub trait UuidRead<'a>: UuidTarget + Sized {
    /// Bound column reader decoding `IrType::Uuid` into `Self`.
    type UuidReader: ColumnReader<'a, Self>;

    /// Binds a `IrType::Uuid` column (rejecting unannotated
    /// `FixedSizeBinary(16)` columns).
    fn bind_uuid(field: &'a IrField, column: &'a IrColumn) -> Result<Self::UuidReader>;
}

impl<'a> UuidRead<'a> for [u8; 16] {
    type UuidReader = column::FixedBytesReader<'a, 16>;

    fn bind_uuid(field: &'a IrField, column: &'a IrColumn) -> Result<Self::UuidReader> {
        column::FixedBytesReader::<16>::bind_uuid(field, column, "[u8; 16] (UUID)")
    }
}

impl<'a, T: UuidRead<'a>> UuidRead<'a> for Option<T> {
    type UuidReader = column::OptionReader<T::UuidReader>;

    fn bind_uuid(field: &'a IrField, column: &'a IrColumn) -> Result<Self::UuidReader> {
        Ok(column::OptionReader::new(T::bind_uuid(field, column)?))
    }
}

/// Compile-time check for `#[parquet(float16)]` (`IrType::Float16`, stored as
/// raw IEEE 754 binary16 bit patterns).
///
/// Implemented for `u16` and `Option<u16>`. Derived `<Struct>Cols` handles for
/// `#[parquet(float16)]` fields have type [`Col<F16>`](Col), accepting [`F16`],
/// raw IEEE 754 binary16 `u16` bits, `f32`, and `f64` literals in filters.
pub trait Float16Target: ParquetType {}
impl Float16Target for u16 {}
impl Float16Target for Option<u16> {}

/// Compile-time check, [`IrType`] constructor, and writer builder selector for
/// `#[parquet(decimal(precision, scale))]`.
///
/// Implemented for `i32` (`MAX_PRECISION = 9`, `Decimal32`), `i64`
/// (`MAX_PRECISION = 18`, `Decimal64`), `i128` (`MAX_PRECISION = 38`,
/// `Decimal128`), and their `Option` wrappers. Enforces
/// `1 <= precision <= MAX_PRECISION` and `0 <= scale <= precision` at compile
/// time, and validates `|v| < 10^precision` for non-null values on write.
pub trait DecimalTarget: ParquetType {
    /// Maximum supported decimal precision for this integer width.
    const MAX_PRECISION: u8;

    /// Column builder writing values as `Decimal32` / `Decimal64` / `Decimal128`
    /// while validating `|v| < 10^P`.
    type Builder<const P: u8, const S: i8>: ColumnBuilder<Self> + Default;

    /// Builds the matching `Decimal32` / `Decimal64` / `Decimal128` data type.
    fn decimal_type(precision: u8, scale: i8) -> IrType;
}

impl DecimalTarget for i32 {
    const MAX_PRECISION: u8 = 9;
    type Builder<const P: u8, const S: i8> = column::DecimalBuilder<i32, P, S>;

    fn decimal_type(precision: u8, scale: i8) -> IrType {
        IrType::Decimal32(precision, scale)
    }
}

impl DecimalTarget for i64 {
    const MAX_PRECISION: u8 = 18;
    type Builder<const P: u8, const S: i8> = column::DecimalBuilder<i64, P, S>;

    fn decimal_type(precision: u8, scale: i8) -> IrType {
        IrType::Decimal64(precision, scale)
    }
}

impl DecimalTarget for i128 {
    const MAX_PRECISION: u8 = 38;
    type Builder<const P: u8, const S: i8> = column::DecimalBuilder<i128, P, S>;

    fn decimal_type(precision: u8, scale: i8) -> IrType {
        IrType::Decimal128(precision, scale)
    }
}

impl<T: DecimalTarget> DecimalTarget for Option<T> {
    const MAX_PRECISION: u8 = T::MAX_PRECISION;
    type Builder<const P: u8, const S: i8> = column::OptionBuilder<T::Builder<P, S>>;

    fn decimal_type(precision: u8, scale: i8) -> IrType {
        T::decimal_type(precision, scale)
    }
}

/// Per-batch decimal reader binder used for fields annotated with
/// `#[parquet(decimal(precision, scale))]`.
///
/// Implemented for `i32`, `i64`, `i128`, and their `Option` wrappers. Unlike
/// plain unannotated integer reads ([`ParquetValueRead`]), which require
/// scale `0` on decimal columns so fractional decimal points are never
/// silently dropped, this trait decodes scaled `Decimal32` / `Decimal64` /
/// `Decimal128` columns of any scale after the field's declared
/// `(precision, scale)` check passes.
pub trait DecimalRead<'a>: DecimalTarget + Sized {
    /// Bound column reader decoding decimal ticks into `Self`.
    type DecimalReader: ColumnReader<'a, Self>;

    /// Binds a `Decimal32` / `Decimal64` / `Decimal128` column of any scale.
    fn bind_decimal(field: &'a IrField, column: &'a IrColumn) -> Result<Self::DecimalReader>;
}

impl<'a, T: DecimalRead<'a>> DecimalRead<'a> for Option<T> {
    type DecimalReader = column::OptionReader<T::DecimalReader>;

    fn bind_decimal(field: &'a IrField, column: &'a IrColumn) -> Result<Self::DecimalReader> {
        Ok(column::OptionReader::new(T::bind_decimal(field, column)?))
    }
}

/// Builds a `Date32` [`IrField`] after checking `T: DateTarget` at compile time.
#[doc(hidden)]
#[must_use]
pub fn date_field<T: DateTarget>(name: &str) -> IrField {
    IrField::new(name, IrType::Date32, T::NULLABLE)
}

/// Builds a `Time32` [`IrField`] after checking `T: Time32Target` at compile
/// time.
#[doc(hidden)]
#[must_use]
pub fn time32_field<T: Time32Target>(name: &str, unit: TimeUnit) -> IrField {
    IrField::new(name, IrType::Time32(unit), T::NULLABLE)
}

/// Builds a `Time64` [`IrField`] after checking `T: Time64Target` at compile
/// time.
#[doc(hidden)]
#[must_use]
pub fn time64_field<T: Time64Target>(name: &str, unit: TimeUnit) -> IrField {
    IrField::new(name, IrType::Time64(unit), T::NULLABLE)
}

/// Builds a `Timestamp` [`IrField`] after checking `T: TimestampTarget` at
/// compile time, falling back to `T::DEFAULT_TZ` when `tz` is `None` or empty.
#[doc(hidden)]
#[must_use]
pub fn timestamp_field<T: TimestampTarget>(
    name: &str,
    unit: TimeUnit,
    tz: Option<&str>,
) -> IrField {
    let tz = tz
        .filter(|s| !s.is_empty())
        .or(T::DEFAULT_TZ)
        .map(Arc::<str>::from);
    IrField::new(name, IrType::Timestamp(unit, tz), T::NULLABLE)
}

/// Builds a `Timestamp` [`IrField`] with an explicit non-empty timezone string
/// after checking `T: ZonedTimestampTarget` at compile time.
#[doc(hidden)]
#[must_use]
pub fn timestamp_field_tz<T: ZonedTimestampTarget>(
    name: &str,
    unit: TimeUnit,
    tz: &str,
) -> IrField {
    assert!(
        !tz.is_empty(),
        "`tz` must not be empty; omit `tz` for a timezone-naive timestamp"
    );
    IrField::new(
        name,
        IrType::Timestamp(unit, Some(Arc::<str>::from(tz))),
        T::NULLABLE,
    )
}

/// Builds a `Uuid` [`IrField`] after checking `T: UuidTarget` at compile time.
#[doc(hidden)]
#[must_use]
pub fn uuid_field<T: UuidTarget>(name: &str) -> IrField {
    IrField::new(name, IrType::Uuid, T::NULLABLE)
}

/// Builds a `Float16` [`IrField`] after checking `T: Float16Target` at compile
/// time.
#[doc(hidden)]
#[must_use]
pub fn float16_field<T: Float16Target>(name: &str) -> IrField {
    IrField::new(name, IrType::Float16, T::NULLABLE)
}

/// Builds a `Decimal*` [`IrField`] after checking `T: DecimalTarget` and
/// precision bounds at compile time.
#[doc(hidden)]
#[must_use]
pub fn decimal_field<T: DecimalTarget, const P: u8, const S: i8>(name: &str) -> IrField {
    const {
        assert!(P >= 1, "decimal precision must be at least 1");
        assert!(
            P <= T::MAX_PRECISION,
            "decimal precision exceeds the capacity of this integer type"
        );
        assert!(S >= 0, "decimal scale must be non-negative");
        assert!(
            (S as u8) <= P,
            "decimal scale must not exceed decimal precision"
        );
    }
    IrField::new(name, T::decimal_type(P, S), T::NULLABLE)
}

/// Builds a `Geometry` [`IrField`] after checking `T: GeometryTarget` at
/// compile time.
#[doc(hidden)]
#[must_use]
pub fn geometry_field<T: GeometryTarget>(name: &str, crs: Option<&str>) -> IrField {
    IrField::new(name, IrType::geometry(crs.map(str::to_owned)), T::NULLABLE)
}

/// Builds a `Geography` [`IrField`] after checking `T: GeographyTarget` at
/// compile time.
#[doc(hidden)]
#[must_use]
pub fn geography_field<T: GeographyTarget>(
    name: &str,
    crs: Option<&str>,
    algorithm: Option<EdgeInterpolationAlgorithm>,
) -> IrField {
    IrField::new(
        name,
        IrType::geography(crs.map(str::to_owned), algorithm),
        T::NULLABLE,
    )
}

/// Verifies that `actual` matches `expected` when a field declares an explicit
/// logical type annotation (unwrapping `Dictionary` value types).
///
/// For `Timestamp`, matches on exact unit and UTC-adjustment semantics
/// (non-empty timezone vs `None` / empty) because Parquet's native
/// `LogicalType::Timestamp` records `isAdjustedToUTC: bool` rather than an
/// IANA timezone name. For `Geometry` and `Geography`, delegates to
/// `par1-ir`'s geospatial compatibility rules across variable-width binary
/// layouts and `Dict` wrappers.
#[doc(hidden)]
pub fn check_expected_type(name: &str, expected: &IrType, actual: &IrType) -> Result<()> {
    check_expected_type_with_metadata(name, expected, actual, __rt::BindMetadata::None)
}

/// Like [`check_expected_type`], using `metadata` to resolve `projjson:<key>`
/// CRS references on geospatial columns.
///
/// Unresolved `projjson:<key>` references follow `par1-ir`'s `CanonicalCrs::Opaque`
/// rule: identical unresolved reference strings compare equal, whereas distinct
/// references, inline PROJJSON objects, and CRS aliases require metadata
/// resolution to match.
#[doc(hidden)]
pub fn check_expected_type_with_metadata(
    name: &str,
    expected: &IrType,
    actual: &IrType,
    metadata: __rt::BindMetadata<'_>,
) -> Result<()> {
    let mut inner = actual;
    while let IrType::Dict { value, .. } = inner {
        inner = value;
    }
    let matches = match (expected, inner) {
        (IrType::Timestamp(eu, etz), IrType::Timestamp(au, atz)) => {
            let expected_utc = etz.as_deref().is_some_and(|s| !s.is_empty());
            let actual_utc = atz.as_deref().is_some_and(|s| !s.is_empty());
            eu == au && expected_utc == actual_utc
        }
        (
            IrType::Decimal32(ep, es) | IrType::Decimal64(ep, es) | IrType::Decimal128(ep, es),
            IrType::Decimal32(ap, as_) | IrType::Decimal64(ap, as_) | IrType::Decimal128(ap, as_),
        ) => ep == ap && es == as_,
        (IrType::Geometry(_, _) | IrType::Geography(_, _), _) => {
            match (expected.geospatial_ref(), inner.geospatial_ref()) {
                (Some(exp_geo), Some(act_geo)) => {
                    par1_ir::geospatial::crs::geospatial_ref_compatible_with_lookup(
                        exp_geo,
                        act_geo,
                        |key| metadata.lookup(key),
                    )
                }
                _ => false,
            }
        }
        (e, a) => e == a,
    };
    if !matches {
        return Err(ParquetError::invalid_input(format!(
            "column {name:?}: expected {expected}, found {actual}"
        )));
    }
    Ok(())
}

/// Checks that a `Map` key type is non-nullable at compile time.
pub(crate) const fn assert_non_null_map_key<K: ParquetType>() {
    assert!(!K::NULLABLE, "Parquet map keys must be non-nullable");
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_format::errors::ParquetErrorKind;

    #[test]
    fn check_expected_type_matches_timestamp_utc_semantics() {
        let ts =
            |unit: TimeUnit, tz: Option<&str>| IrType::Timestamp(unit, tz.map(Arc::<str>::from));

        // Any non-empty timezone matches any other non-empty timezone of the same unit.
        check_expected_type(
            "ts",
            &ts(TimeUnit::Microsecond, Some("America/New_York")),
            &ts(TimeUnit::Microsecond, Some("UTC")),
        )
        .unwrap();
        check_expected_type(
            "ts",
            &ts(TimeUnit::Millisecond, Some("America/New_York")),
            &ts(TimeUnit::Millisecond, Some("Asia/Tokyo")),
        )
        .unwrap();
        // Dictionary-wrapped UTC timestamps also match.
        check_expected_type(
            "ts",
            &ts(TimeUnit::Nanosecond, Some("Europe/Berlin")),
            &IrType::Dict {
                key: par1_ir::schema::DictKey::I32,
                value: Box::new(ts(TimeUnit::Nanosecond, Some("UTC"))),
                ordered: false,
            },
        )
        .unwrap();

        // Naive matches naive (None or empty string).
        check_expected_type(
            "ts",
            &ts(TimeUnit::Microsecond, None),
            &ts(TimeUnit::Microsecond, None),
        )
        .unwrap();
        check_expected_type(
            "ts",
            &ts(TimeUnit::Microsecond, None),
            &ts(TimeUnit::Microsecond, Some("")),
        )
        .unwrap();

        // UTC vs naive mismatches and unit mismatches are rejected.
        for (expected, actual) in [
            (
                ts(TimeUnit::Microsecond, Some("America/New_York")),
                ts(TimeUnit::Microsecond, None),
            ),
            (
                ts(TimeUnit::Microsecond, Some("America/New_York")),
                ts(TimeUnit::Microsecond, Some("")),
            ),
            (
                ts(TimeUnit::Microsecond, None),
                ts(TimeUnit::Microsecond, Some("UTC")),
            ),
            (
                ts(TimeUnit::Microsecond, None),
                ts(TimeUnit::Microsecond, Some("America/New_York")),
            ),
            (
                ts(TimeUnit::Microsecond, Some("America/New_York")),
                ts(TimeUnit::Millisecond, Some("UTC")),
            ),
        ] {
            let err = check_expected_type("ts", &expected, &actual).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected={expected}, actual={actual}: {err:?}"
            );
        }
    }

    #[test]
    fn row_batch_builder_default_push_slice_rolls_back_on_error() {
        struct ManualBatchBuilder {
            ids: column::PrimitiveBuilder<i32>,
            amounts: column::DecimalBuilder<i32, 5, 2>,
        }

        impl RowBatchBuilder<(i32, i32)> for ManualBatchBuilder {
            fn push(&mut self, row: &(i32, i32)) -> Result<()> {
                let prev = self.ids.len();
                self.ids.push(&row.0)?;
                if let Err(err) = self.amounts.push(&row.1) {
                    self.truncate(prev);
                    return Err(err);
                }
                Ok(())
            }

            fn len(&self) -> usize {
                self.ids.len()
            }

            fn truncate(&mut self, len: usize) {
                self.ids.truncate(len);
                self.amounts.truncate(len);
            }

            fn finish(&mut self) -> Result<IrBatch> {
                let schema = Arc::new(IrSchema::new(vec![
                    IrField::new("id", IrType::Int32, false),
                    IrField::new("amount", IrType::Decimal32(5, 2), false),
                ]));
                let len = self.ids.len();
                let cols = vec![self.ids.finish()?, self.amounts.finish()?];
                Ok(IrBatch::try_new(schema, cols, len)?)
            }
        }

        let mut builder = ManualBatchBuilder {
            ids: column::PrimitiveBuilder::default(),
            amounts: column::DecimalBuilder::default(),
        };
        builder.push(&(1, 100)).unwrap();
        let err = builder
            .push_slice(&[(2, 200), (3, 100_000), (4, 400)])
            .unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert_eq!(builder.len(), 1);

        builder.push_slice(&[(5, 500), (6, -600)]).unwrap();
        let batch = builder.finish().unwrap();
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(
            batch.columns()[0].as_scalar_slice::<i32>(),
            Some(&[1, 5, 6][..])
        );
        assert_eq!(
            batch.columns()[1].as_scalar_slice::<i32>(),
            Some(&[100, 500, -600][..])
        );
    }

    #[test]
    fn row_field_helpers_expose_path_leaf_field_id_and_default_flag() {
        let field = RowField {
            steps: vec![
                RowFieldStep {
                    name: "outer".to_string(),
                    field_id: Some(10),
                    has_default: false,
                },
                RowFieldStep {
                    name: "inner".to_string(),
                    field_id: None,
                    has_default: true,
                },
            ],
        };
        assert_eq!(field.path(), vec!["outer", "inner"]);
        assert_eq!(field.field_id(), None);
        assert!(field.has_default());

        let with_leaf_id = RowField {
            steps: vec![
                RowFieldStep {
                    name: "outer".to_string(),
                    field_id: Some(10),
                    has_default: false,
                },
                RowFieldStep {
                    name: "a".to_string(),
                    field_id: Some(11),
                    has_default: false,
                },
            ],
        };
        assert_eq!(with_leaf_id.path(), vec!["outer", "a"]);
        assert_eq!(with_leaf_id.field_id(), Some(11));
        assert!(!with_leaf_id.has_default());
    }

    #[test]
    fn check_expected_type_with_metadata_validates_geospatial_crs_and_algorithms() {
        use std::collections::BTreeMap;

        use par1_format::metadata::KeyValue;
        use par1_ir::schema::{BinaryLayout, DictKey};

        let projjson_3857_a = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
        let projjson_3857_b = r#"{"id":{"code":3857,"authority":"EPSG"},"name":"WGS 84 / Pseudo-Mercator","type":"ProjectedCRS"}"#;
        let projjson_4326 = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#;

        let kvs = [
            KeyValue::new("local".to_owned(), Some(projjson_3857_a.to_owned())),
            KeyValue::new("wgs84".to_owned(), Some(projjson_4326.to_owned())),
        ];
        let map = BTreeMap::from([
            ("local".to_owned(), projjson_3857_a.to_owned()),
            ("wgs84".to_owned(), projjson_4326.to_owned()),
        ]);

        // Layouts and dictionary wrappers match; CRS84 <-> EPSG:4326 aliases match.
        let geom_default = IrType::geometry(None);
        let geom_4326_view =
            IrType::geometry_with_layout(BinaryLayout::BinaryView, Some("EPSG:4326".to_owned()));
        let geom_4326_dict = IrType::dict(
            DictKey::I32,
            IrType::geometry_with_layout(BinaryLayout::LargeBinary, Some("OGC:CRS84".to_owned())),
        );
        check_expected_type("g", &geom_default, &geom_4326_view).unwrap();
        check_expected_type("g", &geom_default, &geom_4326_dict).unwrap();

        // projjson:<key> resolves through both KeyValues and Map metadata, and matches reordered PROJJSON.
        let geom_proj_key = IrType::geometry(Some("projjson:local".to_owned()));
        let geom_proj_inline = IrType::geometry(Some(projjson_3857_b.to_owned()));
        check_expected_type_with_metadata(
            "g",
            &geom_proj_inline,
            &geom_proj_key,
            __rt::BindMetadata::KeyValues(&kvs),
        )
        .unwrap();
        check_expected_type_with_metadata(
            "g",
            &geom_proj_inline,
            &geom_proj_key,
            __rt::BindMetadata::Map(&map),
        )
        .unwrap();
        // Without metadata, unresolved projjson:<key> cannot match inline PROJJSON or default CRS.
        assert!(matches!(
            check_expected_type_with_metadata(
                "g",
                &geom_proj_inline,
                &geom_proj_key,
                __rt::BindMetadata::None,
            )
            .unwrap_err()
            .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        check_expected_type_with_metadata(
            "g",
            &geom_default,
            &IrType::geometry(Some("projjson:wgs84".to_owned())),
            __rt::BindMetadata::KeyValues(&kvs),
        )
        .unwrap();

        // Geography defaults omitted algorithm to SPHERICAL and rejects mismatches, Geometry, and plain Binary.
        let geog_default = IrType::geography(None, None);
        let geog_sph = IrType::geography_with_layout(
            BinaryLayout::BinaryView,
            Some("EPSG:4326".to_owned()),
            Some(EdgeInterpolationAlgorithm::SPHERICAL),
        );
        let geog_karney = IrType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY));
        check_expected_type("gg", &geog_default, &geog_sph).unwrap();

        for (expected, actual) in [
            (&geog_default, &geog_karney),
            (&geog_default, &geom_default),
            (&geom_default, &geog_default),
            (&geom_default, &IrType::Binary),
            (&geog_default, &IrType::BinaryView),
            (&geom_default, &IrType::Utf8),
            (
                &geom_default,
                &IrType::geometry(Some("EPSG:3857".to_owned())),
            ),
        ] {
            let err = check_expected_type("col", expected, actual).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for expected={expected}, actual={actual}, got {err:?}"
            );
        }
    }
}
