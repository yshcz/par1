//! Rust support for reading and writing Apache Parquet from other languages.
//!
//! `par1-bridge` connects a language binding to the `par1` reader and writer.
//! The binding defines how the host language represents schemas, data
//! sources, and results. On the Rust side, both reads and writes use
//! `ir::IrBatch` for columnar data and `ir::IrSchema` for its layout.
//! I/O can stay on the host event loop. The crate requires neither Apache
//! Arrow nor a Rust async runtime.
//!
//! No features are enabled by default. A binding that reads Snappy-compressed
//! files needs the `reader` and `snap` features.
//!
//! ```toml
//! [dependencies]
//! par1-bridge = { path = "../../crates/par1-bridge", features = ["reader", "snap"] }
//! ```
//!
//! The `reader` and `writer` features are independent. The `codecs` feature
//! enables all bundled compression codecs. The `full` feature combines all three.
//!
//! # Reading from a host data source
//!
//! A JavaScript binding can read a file from an object store through a
//! host function that fetches byte ranges. Given the file size,
//! `MetadataDriver` requests the ranges it needs to read the footer.
//! The binding calls the function for each range and uses the fetch ID
//! to report the result or error to the driver.
//! Once the metadata is complete, the driver yields a `ParquetFile`.
//!
//! The file's schema determines how to interpret filter literals. For
//! example, the JavaScript number `1` can represent an integer or a
//! floating-point value. The binding calls `FilterSchema::bind` to determine
//! the column's value type before converting the literal. `FilterSchema::lower`
//! then turns the expression into filters for the scan.
//!
//! Given the file and scan options, `ScanDriver` uses the same range
//! request loop to produce one batch at a time. The `driver` module shows
//! both loops in Rust.
//!
//! # Returning a column to the caller
//!
//! A binding can expose a column as a typed array and a separate validity
//! bitmap. When the caller asks for a slice, the first value and the first
//! validity bit may both start partway through their buffers. The helpers
//! in [`column`](mod@column) account for these offsets.
//!
//! For the last two scores in `[80, null, 95]`, [`fixed_values`] shares storage
//! with the original column. [`aligned_validity`] repacks the validity bits
//! so that bit zero describes the first exported row.
//!
//! ```
//! # use par1_ir::{IrBuf, IrColumn, IrType, RawBuf, Validity};
//! use par1_bridge::{aligned_validity, fixed_values};
//!
//! # fn main() -> par1_bridge::Result<()> {
//! # let valid = Validity::try_new(RawBuf::from_vec(vec![0b101]), 0, 3)?;
//! # let scores = IrColumn::from_typed(
//! #     &IrType::Int32, IrBuf::from_vec(vec![80_i32, 0, 95]), 0, 3, valid,
//! # )?;
//! // `scores` is an Int32 column containing [80, null, 95].
//! let slice = scores.slice(1, 2)?;
//! let (width, values) = fixed_values(&slice)?;
//! let validity = aligned_validity(&slice).expect("the slice contains a null");
//!
//! assert_eq!(values.as_bytes().len(), 2 * width as usize);
//! assert_eq!(validity.null_count, 1);
//! # assert_eq!(validity.bytes.as_bytes()[0] & 0b11, 0b10);
//! # Ok(())
//! # }
//! ```
//!
//! If the host array borrows the bytes, the binding must keep the buffer
//! alive until the host releases the array. For strings and binary data,
//! [`flatten_bytes`] returns offsets and a contiguous data buffer.
//!
//! # Writing to a host stream
//!
//! The binding translates the caller's [schema] and [options] into Rust
//! values and builds each `IrBatch` against the same schema. As
//! `ParquetWriter` encodes batches, `ChunkedWriteSink` collects the bytes
//! into chunks. Between batches, the binding drains completed chunks and
//! forwards them to the host stream in order. After the writer finishes,
//! the binding drains the remaining chunks, including the Parquet footer.
//!
//! # Reporting errors
//!
//! [`BridgeError`] pairs a stable [error code](ErrorCode::as_str) with a
//! [message](BridgeError::message). Exposing both lets callers distinguish
//! invalid input from an I/O failure without parsing the message.

#![forbid(unsafe_code)]

pub mod column;
#[cfg(feature = "reader")]
pub mod driver;
pub mod error;
#[cfg(feature = "reader")]
pub mod filter;
pub mod options;
pub mod schema;
#[cfg(feature = "writer")]
pub mod write_sink;

pub use column::{
    AlignedBitmap, FlatBytes, FlatOffsets, aligned_boolean_values, aligned_validity, fixed_values,
    flatten_bytes,
};
#[cfg(feature = "reader")]
pub use driver::{FetchId, FetchRequest, MetadataDriver, MetadataStep, ScanDriver, ScanStep};
pub use error::{BridgeError, ErrorCode};
#[cfg(feature = "reader")]
pub use filter::{
    BoundColumn, ColumnUse, FilterExpr, FilterSchema, MAX_FILTER_DEPTH, lower_filter_expr,
};
pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
#[cfg(feature = "writer")]
pub use write_sink::{ChunkedWriteSink, DEFAULT_CHUNK_SIZE};

/// Re-exported `par1-format` types needed by language bindings.
pub mod format {
    /// Parquet geospatial statistics and bounding-box types.
    pub mod geospatial {
        pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
    }

    /// Parquet wire compression codec and geospatial algorithm names.
    pub mod types {
        pub use par1_format::types::{CompressionCodec, EdgeInterpolationAlgorithm};
    }
}

/// Re-exported `par1-io` traits and hints needed by language bindings.
pub mod io {
    pub use par1_io::{IoHints, ReadAt};
}

/// Re-exported `par1-ir` schema, buffer, and columnar data types needed by
/// language bindings.
pub mod ir {
    pub use par1_ir::{BitSlice, IrBatch, IrError, IrField, IrSchema, IrType};

    /// Owned and aligned buffer primitives.
    pub mod buffer {
        pub use par1_ir::buffer::{InitBuf, IrBuf, RawBuf};
    }

    /// Columnar data and dictionary key representations.
    pub mod column {
        pub use par1_ir::column::{DictKeys, IrColumn, IrData};
    }

    /// Offset and list-view range buffers.
    pub mod offset {
        pub use par1_ir::offset::{ListViewRanges, Offset, Offsets};
    }

    /// Schema definitions and Parquet layout helpers.
    pub mod schema {
        pub use par1_ir::schema::{
            BinaryLayout, DictKey, IrField, IrMap, IrSchema, IrType, MAX_TYPE_DEPTH,
            PARQUET_FIELD_ID_META_KEY, fixed_layout_of, ir_to_parquet_schema,
        };
    }
}

/// Re-exported `par1-reader` types needed by language bindings.
#[cfg(feature = "reader")]
pub mod reader {
    pub use par1_reader::{
        ColumnPredicate, ColumnSelector, Columns, FooterOptions, GroupRows, IoBudget, OpenOptions,
        ParquetFile, ParquetReader, PruningOptions, Rows, ScalarValue, ScanMetrics, ScanOptions,
        SchemaOptions, ValuePredicate, VirtualColumn, col,
    };
}

/// Re-exported `par1-writer` types needed by language bindings.
#[cfg(feature = "writer")]
pub mod writer {
    pub use par1_writer::{
        BloomFilterOptions, ColumnEncoder, ColumnInput, ColumnOptions, EncodedChunk, InputKind,
        ParquetWriter, WriteLeaf, WriteMetrics, WriteOptions, shred_column_into,
    };
}

// Compile-time `Send` / `Sync` / `Copy` assertions for public bridge types.
const _: () = {
    #[cfg(feature = "reader")]
    const fn send<T: Send>() {}
    const fn send_sync_static<T: Send + Sync + 'static>() {}
    const fn copy_eq<T: Copy + Eq>() {}

    copy_eq::<ErrorCode>();
    send_sync_static::<ErrorCode>();
    send_sync_static::<BridgeError>();
    send_sync_static::<AlignedBitmap>();
    send_sync_static::<FlatBytes>();
    send_sync_static::<FlatOffsets>();
    #[cfg(feature = "reader")]
    {
        copy_eq::<ColumnUse>();
        copy_eq::<FetchRequest>();
        send_sync_static::<BoundColumn>();
        send_sync_static::<ColumnUse>();
        send_sync_static::<FetchRequest>();
        send_sync_static::<FilterExpr>();
        send::<MetadataDriver<par1_reader::ParquetFile>>();
        send::<MetadataDriver<par1_reader::ParquetFooter>>();
        send::<ScanDriver>();
    }
    #[cfg(feature = "writer")]
    {
        send_sync_static::<ChunkedWriteSink>();
    }
};
