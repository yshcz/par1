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
//! # Translating host schemas and options
//!
//! [`schema`] provides canonical type names, primitive and unit parsers, and
//! iterative validation for `IrSchema` definitions. [`options`] converts
//! host-facing option names into `par1` compression, encoding, field-matching,
//! and I/O hint settings.
//!
//! # Reporting errors
//!
//! [`BridgeError`] pairs a stable [error code](ErrorCode::as_str) with a
//! [message](BridgeError::message). Exposing both lets callers distinguish
//! invalid input from an I/O failure without parsing the message.

#![forbid(unsafe_code)]

pub mod error;
pub mod options;
pub mod schema;

pub use error::{BridgeError, ErrorCode};
pub use par1_format::errors::{ParquetError, ParquetErrorKind, Result};

/// Re-exported `par1-format` types needed by language bindings.
pub mod format {
    /// Parquet wire compression codec names.
    pub mod types {
        pub use par1_format::types::CompressionCodec;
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
            DictKey, IrField, IrMap, IrSchema, IrType, MAX_TYPE_DEPTH, PARQUET_FIELD_ID_META_KEY,
            fixed_layout_of, ir_to_parquet_schema,
        };
    }
}

/// Re-exported `par1-reader` types needed by language bindings.
#[cfg(feature = "reader")]
pub mod reader {
    pub use par1_reader::{
        ColumnCondition, ColumnSelector, Columns, FooterOptions, GroupRows, IoBudget, OpenOptions,
        ParquetFile, ParquetReader, Predicate, PruningOptions, Rows, ScalarValue, ScanMetrics,
        ScanOptions, SchemaOptions, VirtualColumn, col,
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
    const fn send_sync_static<T: Send + Sync + 'static>() {}
    const fn copy_eq<T: Copy + Eq>() {}

    copy_eq::<ErrorCode>();
    send_sync_static::<ErrorCode>();
    send_sync_static::<BridgeError>();
};
