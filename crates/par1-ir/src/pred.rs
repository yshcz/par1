//! Predicate data types shared between `par1-row` (`Col`) and `par1-reader`.
//!
//! `par1-reader::filter` re-exports these types directly and implements
//! `From<ColFilter> for Filter`, so model crates can build filters that pass
//! straight into `ReadOptions`.

use std::sync::Arc;

use bytes::Bytes;

/// Identifies the leaf column targeted by a single-column filter.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnTarget {
    /// A Parquet leaf column by index.
    Leaf(usize),
    /// A flat top-level column by its name in the output schema of the read
    /// (the Parquet name, unless a requested schema renamed it).
    Name(String),
    /// A leaf column by Parquet path, one Parquet name per level.
    Path(Vec<String>),
    /// A leaf column by Parquet `field_id`.
    FieldId(i32),
}

/// A typed literal in the domain of a column.
///
/// Floats compare with SQL semantics: `-0.0 == +0.0`, and `NaN` satisfies
/// neither [`ColumnPred::Eq`] nor [`ColumnPred::Range`]. Decimals carry their
/// unscaled integer value (`Int32`, `Int64`, or `Int128`) or big-endian
/// `Bytes`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    /// A `BOOLEAN`.
    Bool(bool),
    /// An `INT32`, or a logical type stored as one.
    Int32(i32),
    /// An `INT64`, or a logical type stored as one.
    Int64(i64),
    /// A `FLOAT`.
    Float32(f32),
    /// A `DOUBLE`.
    Float64(f64),
    /// A decimal's unscaled value (or unsigned 64-bit integer value).
    Int128(i128),
    /// A `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`.
    Bytes(Bytes),
    /// A timestamp measured in nanoseconds since the Unix epoch (`1970-01-01T00:00:00`).
    ///
    /// When `utc` is `true`, the literal is an instant matching UTC-adjusted
    /// `Timestamp(_, Some(_))` columns; when `false`, it is a civil wall-clock
    /// value matching `Timestamp(_, None)` columns. Converted to the target
    /// column's unit using exact Euclidean bound tightening during filter
    /// compilation.
    TimestampNanos {
        /// Nanoseconds relative to `1970-01-01T00:00:00`.
        nanos: i128,
        /// Whether this timestamp represents a UTC-adjusted instant.
        utc: bool,
    },
    /// A wall-clock time of day in nanoseconds since midnight (`0..86_400_000_000_000`).
    ///
    /// Converted to the target `Time32` / `Time64` column's unit using exact
    /// Euclidean bound tightening during filter compilation.
    TimeNanos(i64),
}

/// A structured single-column predicate understood by the reader across every
/// tier: metadata pruning (statistics, page index, bloom filters), dictionary
/// mask caching, and raw-buffer page offload.
///
/// A NULL value satisfies only [`Self::IsNull`] unless `null_allowed` is set.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ColumnPred {
    /// The value is NULL.
    IsNull,
    /// The value is not NULL.
    IsNotNull,
    /// The value equals this literal.
    Eq(ScalarValue),
    /// The value differs from this literal.
    NotEq(ScalarValue),
    /// The value lies between optional bounds; `true` makes a bound inclusive.
    Range {
        /// Optional lower bound and inclusivity flag.
        lower: Option<(ScalarValue, bool)>,
        /// Optional upper bound and inclusivity flag.
        upper: Option<(ScalarValue, bool)>,
    },
    /// The value belongs to this set.
    In(Arc<[ScalarValue]>),
    /// The value does not belong to this set.
    NotIn(Arc<[ScalarValue]>),
    /// The byte representation starts with this prefix.
    StartsWith(Bytes),
    /// The byte representation ends with this suffix.
    EndsWith(Bytes),
    /// The byte representation contains this substring.
    Contains(Bytes),
    /// The byte representation does not contain this substring.
    NotContains(Bytes),
    /// Matches (or, when `negated`, rejects) a SQL `LIKE` pattern where `%`
    /// matches zero or more elements, `_` matches one Unicode scalar value on
    /// UTF-8 columns or one byte on binary columns, and an optional `escape`
    /// byte quotes the following element.
    ///
    /// UTF-8 columns require an ASCII `escape` byte (`< 0x80`); binary columns
    /// accept any byte. A trailing `escape` byte matches itself literally.
    Like {
        /// Raw pattern bytes.
        pattern: Bytes,
        /// Optional escape byte (for example, `Some(b'\\')`).
        escape: Option<u8>,
        /// Whether the match result is inverted (`NOT LIKE`).
        negated: bool,
    },
}

/// A single-column structured filter built from a typed `par1-row` `Col` handle.
///
/// Converts directly into `par1_reader::Filter` via `From` / `Into`.
#[derive(Debug, Clone, PartialEq)]
pub struct ColFilter {
    /// Target leaf column.
    pub target: ColumnTarget,
    /// Structured predicate.
    pub pred: ColumnPred,
    /// Whether logically NULL rows also pass.
    pub null_allowed: bool,
}

impl ColFilter {
    /// Creates a new filter with `null_allowed = false`.
    #[must_use]
    pub const fn new(target: ColumnTarget, pred: ColumnPred) -> Self {
        Self {
            target,
            pred,
            null_allowed: false,
        }
    }

    /// Allows logically NULL rows to pass this predicate.
    #[must_use]
    pub const fn or_null(mut self) -> Self {
        self.null_allowed = true;
        self
    }
}
