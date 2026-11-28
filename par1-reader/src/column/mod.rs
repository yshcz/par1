//! Decoding of one column chunk into Arrow arrays: [`ColumnChunkReader`].
//!
//! The reader walks the pages of a chunk held in memory ([`page`]), decodes
//! the definition levels and the values of each data page straight into the
//! buffers of the batch being built ([`chunk`](mod@chunk)), with one family
//! of value decoders per kind of Arrow array ([`fixed`](mod@fixed),
//! [`bytes`]), and hands out the batch as an array.
//!
//! Only flat columns are read for now (maximum repetition level 0, maximum
//! definition level 0 or 1), in the PLAIN, dictionary (`PLAIN_DICTIONARY`,
//! `RLE_DICTIONARY`) and boolean `RLE` encodings; the DELTA encodings,
//! BYTE_STREAM_SPLIT, nested columns and Arrow dictionary targets are
//! [`ParquetError::NYI`].

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "FileDecoder does not read columns yet")
)]

mod bytes;
mod chunk;
mod fixed;
mod page;

#[cfg(test)]
mod tests;

use arrow_array::ArrayRef;
use arrow_array::types::*;
use arrow_buffer::{IntervalDayTime, IntervalMonthDayNano, i256};
use arrow_schema::{DataType, IntervalUnit, TimeUnit};
use par1_compress::{Decompressor, MAX_PAGE_LEN};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunkMetaData;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{CompressionCodec, Type as PhysicalType};
use par1_kernel::plain::decode::Int96Unit;

use crate::metadata::Utf8Mode;
use bytes::{Offsets, Views};
use chunk::{Chunk, ChunkDecode, Family, NullChunk};
use fixed::{
    Bool, ByteDecimal, Cast, Fixed, FixedBinary, FixedMap, FlbaDecimal, Int96, Native, Plain,
};
use page::Pages;

/// How much larger than the footer's `total_uncompressed_size` of its
/// chunk a page may claim to be once decompressed; see
/// [`ChunkMeta::from_metadata`].
pub(crate) const PAGE_SIZE_SLACK: usize = 64 * 1024;

/// What the footer says about a column chunk, as the reader uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkMeta {
    /// The codec of the pages.
    pub(crate) codec: CompressionCodec,
    /// The number of values (levels) of the chunk, nulls included: for a
    /// flat column, its rows. The data pages must hold exactly this many.
    pub(crate) num_values: u64,
    /// The largest body a page may decompress to. Memory for a page is
    /// reserved only up to this bound, before decompressing it.
    pub(crate) max_page_size: usize,
    /// The file offset of the first byte of the chunk, for errors.
    pub(crate) file_offset: u64,
}

impl ChunkMeta {
    /// The chunk of `meta`, whose bytes start at `file_offset` in the file.
    ///
    /// A page may decompress to at most the chunk's
    /// `total_uncompressed_size` (which includes every page and header)
    /// plus [`PAGE_SIZE_SLACK`], for writers that get it a little wrong,
    /// and never more than [`MAX_PAGE_LEN`] (`i32::MAX`, the largest size a
    /// page header holds). A negative count of values is an error.
    pub(crate) fn from_metadata(meta: &ColumnChunkMetaData, file_offset: u64) -> Result<Self> {
        let num_values = u64::try_from(meta.num_values).map_err(|_| {
            ParquetError::General(format!("column chunk with {} values", meta.num_values))
        })?;
        let total = usize::try_from(meta.total_uncompressed_size.max(0)).unwrap_or(usize::MAX);
        Ok(Self {
            codec: meta.compression,
            num_values,
            max_page_size: total.saturating_add(PAGE_SIZE_SLACK).min(MAX_PAGE_LEN),
            file_offset,
        })
    }
}

/// How a column chunk is read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ChunkOptions {
    /// Verify the CRC-32 of every page that has one before decoding it;
    /// a mismatch is [`ParquetError::ChecksumMismatch`]. Pages skipped
    /// without being decoded are not verified.
    pub(crate) verify_checksums: bool,
    /// How strings are checked; only [`Utf8Mode::Strict`] is implemented.
    pub(crate) utf8: Utf8Mode,
}

/// The reader of one flat column chunk, held in memory, into Arrow arrays of
/// one type.
///
/// Reads are batches of rows ([`Self::read`]), mixed freely with skips
/// ([`Self::skip`]); either crosses page boundaries. Each data page is
/// decoded straight into the buffers of the batch being built, and the
/// batch becomes the array without a copy. A page that a skip passes
/// entirely is neither decompressed nor checksummed, and the dictionary page
/// is decoded only once a dictionary-encoded page is read.
///
/// # Arrays
///
/// The array is of the target type, its validity absent when the batch has
/// no null. For a `Utf8View` or `BinaryView` target, values of more than 12
/// bytes point into the page they come from, which the array keeps alive
/// (an uncompressed page is a slice of the chunk's `Bytes`, so the array
/// keeps the chunk).
///
/// Values follow the arrow-rs reader, but for an `INT96` timestamp that
/// the target unit cannot hold in an `i64` (for nanoseconds, outside
/// 1677-2262), which is an error here where arrow-rs wraps it to a wrong
/// value.
///
/// # Untrusted input
///
/// Page headers, sizes, counts, levels and indices are claims, checked
/// before anything is allocated or looped on: every error is a
/// [`ParquetError`], never a panic. The data pages must hold exactly the
/// values of [`ChunkMeta::num_values`]: a page past them, or the end of the
/// bytes before them, is an error. After an error the reader is spent: any
/// further call fails.
pub(crate) struct ColumnChunkReader {
    inner: Box<dyn ChunkDecode>,
    data_type: DataType,
}

impl std::fmt::Debug for ColumnChunkReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColumnChunkReader")
            .field("data_type", &self.data_type)
            .field("rows_left", &self.inner.rows_left())
            .finish_non_exhaustive()
    }
}

impl ColumnChunkReader {
    /// The reader of the chunk whose bytes are `data`, from its first page
    /// (the dictionary page, if any) to at least the end of its last data
    /// page, of the leaf `column`, into arrays of `data_type`.
    ///
    /// `data_type` is one the Parquet type of `column` reads as (see
    /// [`par1_arrow::read_schema::ParquetField`] for the table of accepted
    /// targets). The reader takes ownership of a decompressor for the
    /// chunk's codec.
    ///
    /// # Errors
    ///
    /// [`ParquetError::NYI`] for a nested column (maximum repetition level
    /// above 0 or maximum definition level above 1), an Arrow dictionary
    /// target, [`Utf8Mode::Replace`], or a codec that is disabled or not
    /// implemented; [`ParquetError::General`] for a target the column cannot
    /// be read as, or a `FIXED_LEN_BYTE_ARRAY` without a positive length.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let nullable = match (column.max_rep_level(), column.max_def_level()) {
            (0, 0) => false,
            (0, 1) => true,
            (rep, def) => {
                return crate::nyi(format_args!(
                    "Reading column {} with maximum repetition level {rep} and definition level {def}",
                    column.path().parts().join(".")
                ));
            }
        };
        if options.utf8 != Utf8Mode::Strict {
            return crate::nyi("Replacing invalid UTF-8");
        }

        let pages = Pages::new(
            data,
            chunk.file_offset,
            chunk.num_values,
            Decompressor::try_new(chunk.codec)?,
            chunk.max_page_size,
            options.verify_checksums,
        );
        let inner = select(pages, chunk.num_values, nullable, column, data_type)?;
        Ok(Self {
            inner,
            data_type: data_type.clone(),
        })
    }

    /// Reads the next rows, at most `n`, as an array of the target type.
    ///
    /// `n` is the batch size: it bounds the memory of the batch, which the
    /// chunk's claims cannot (a few bytes of a page can stand for billions
    /// of nulls).
    ///
    /// Returns fewer than `n` rows only at the end of the chunk (an empty
    /// array once it is exhausted) or when the next value would overflow
    /// the 32-bit offsets of a `Utf8` or `Binary` array; the next read goes
    /// on from there.
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        self.inner.read(n)
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer than `n` only at the end of the chunk.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.inner.skip(n)
    }

    /// The rows not read or skipped yet, per the footer.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.rows_left()
    }

    /// The type of the arrays read.
    pub(crate) fn data_type(&self) -> &DataType {
        &self.data_type
    }
}

/// A chunk reader of `family`.
fn chunk<F: Family>(pages: Pages, rows: u64, nullable: bool, family: F) -> Box<dyn ChunkDecode> {
    Box::new(Chunk::new(pages, rows, nullable, family))
}

/// The chunk reader of the leaf `column` into arrays of `target`.
fn select(
    pages: Pages,
    rows: u64,
    nullable: bool,
    column: &ColumnDescriptor,
    target: &DataType,
) -> Result<Box<dyn ChunkDecode>> {
    use DataType as D;
    use PhysicalType as P;

    // A primitive array of `$arrow` whose values `$kind` decodes.
    macro_rules! fixed {
        ($kind:expr, $arrow:ty) => {
            fixed::<_, $arrow>(pages, rows, nullable, $kind, target)
        };
    }
    // The same, for the four units of a timestamp or duration.
    macro_rules! by_unit {
        ($unit:expr, $kind:expr, [$s:ty, $ms:ty, $us:ty, $ns:ty]) => {
            match $unit {
                TimeUnit::Second => fixed!($kind, $s),
                TimeUnit::Millisecond => fixed!($kind, $ms),
                TimeUnit::Microsecond => fixed!($kind, $us),
                TimeUnit::Nanosecond => fixed!($kind, $ns),
            }
        };
    }
    macro_rules! timestamp {
        ($unit:expr, $kind:expr) => {
            by_unit!(
                $unit,
                $kind,
                [
                    TimestampSecondType,
                    TimestampMillisecondType,
                    TimestampMicrosecondType,
                    TimestampNanosecondType
                ]
            )
        };
    }

    let physical = column.physical_type();
    let width = || match column.type_length() {
        Some(w) if w > 0 => Ok(w as usize),
        w => Err(ParquetError::General(format!(
            "FIXED_LEN_BYTE_ARRAY column of length {w:?}"
        ))),
    };

    match (physical, target) {
        (_, D::Null) => Ok(Box::new(NullChunk::new(pages, rows))),
        (_, D::Dictionary(_, _)) => crate::nyi("Reading a column as an Arrow dictionary"),

        (P::BOOLEAN, D::Boolean) => Ok(chunk(pages, rows, nullable, Bool::new())),

        (P::INT32, D::Int32) => fixed!(Native::<i32>::new(), Int32Type),
        (P::INT32, D::UInt32) => fixed!(Native::<u32>::new(), UInt32Type),
        (P::INT32, D::Date32) => fixed!(Native::<i32>::new(), Date32Type),
        (P::INT32, D::Time32(TimeUnit::Second)) => fixed!(Native::<i32>::new(), Time32SecondType),
        (P::INT32, D::Time32(TimeUnit::Millisecond)) => {
            fixed!(Native::<i32>::new(), Time32MillisecondType)
        }
        (P::INT32, D::Decimal32(_, _)) => fixed!(Native::<i32>::new(), Decimal32Type),
        (P::INT32, D::Int8) => fixed!(Cast::new(|v: i32| v as i8), Int8Type),
        (P::INT32, D::Int16) => fixed!(Cast::new(|v: i32| v as i16), Int16Type),
        (P::INT32, D::UInt8) => fixed!(Cast::new(|v: i32| v as u8), UInt8Type),
        (P::INT32, D::UInt16) => fixed!(Cast::new(|v: i32| v as u16), UInt16Type),
        (P::INT32, D::Int64) => fixed!(Cast::new(|v: i32| i64::from(v)), Int64Type),
        (P::INT32, D::Date64) => {
            fixed!(Cast::new(|v: i32| i64::from(v) * 86_400_000), Date64Type)
        }
        (P::INT32, D::Timestamp(unit, _)) => timestamp!(unit, Cast::new(|v: i32| i64::from(v))),
        (P::INT32, D::Decimal64(_, _)) => fixed!(Cast::new(|v: i32| i64::from(v)), Decimal64Type),
        (P::INT32, D::Decimal128(_, _)) => {
            fixed!(Cast::new(|v: i32| i128::from(v)), Decimal128Type)
        }
        (P::INT32, D::Decimal256(_, _)) => fixed!(
            Cast::new(|v: i32| i256::from_i128(v.into())),
            Decimal256Type
        ),

        (P::INT64, D::Int64) => fixed!(Native::<i64>::new(), Int64Type),
        (P::INT64, D::UInt64) => fixed!(Native::<u64>::new(), UInt64Type),
        (P::INT64, D::Date64) => fixed!(Native::<i64>::new(), Date64Type),
        (P::INT64, D::Time64(TimeUnit::Microsecond)) => {
            fixed!(Native::<i64>::new(), Time64MicrosecondType)
        }
        (P::INT64, D::Time64(TimeUnit::Nanosecond)) => {
            fixed!(Native::<i64>::new(), Time64NanosecondType)
        }
        (P::INT64, D::Timestamp(unit, _)) => timestamp!(unit, Native::<i64>::new()),
        (P::INT64, D::Duration(unit)) => by_unit!(
            unit,
            Native::<i64>::new(),
            [
                DurationSecondType,
                DurationMillisecondType,
                DurationMicrosecondType,
                DurationNanosecondType
            ]
        ),
        (P::INT64, D::Decimal32(_, _)) => fixed!(Cast::new(|v: i64| v as i32), Decimal32Type),
        (P::INT64, D::Decimal64(_, _)) => fixed!(Native::<i64>::new(), Decimal64Type),
        (P::INT64, D::Decimal128(_, _)) => {
            fixed!(Cast::new(|v: i64| i128::from(v)), Decimal128Type)
        }
        (P::INT64, D::Decimal256(_, _)) => fixed!(
            Cast::new(|v: i64| i256::from_i128(v.into())),
            Decimal256Type
        ),

        (P::INT96, D::Timestamp(unit, _)) => timestamp!(unit, Int96(int96_unit(*unit))),

        (P::FLOAT, D::Float32) => fixed!(Native::<f32>::new(), Float32Type),
        (P::DOUBLE, D::Float64) => fixed!(Native::<f64>::new(), Float64Type),

        (P::BYTE_ARRAY, D::Utf8) => Ok(chunk(pages, rows, nullable, Offsets::<i32>::new(true))),
        (P::BYTE_ARRAY, D::LargeUtf8) => {
            Ok(chunk(pages, rows, nullable, Offsets::<i64>::new(true)))
        }
        (P::BYTE_ARRAY, D::Binary) => Ok(chunk(pages, rows, nullable, Offsets::<i32>::new(false))),
        (P::BYTE_ARRAY, D::LargeBinary) => {
            Ok(chunk(pages, rows, nullable, Offsets::<i64>::new(false)))
        }
        (P::BYTE_ARRAY, D::Utf8View) => Ok(chunk(pages, rows, nullable, Views::new(true))),
        (P::BYTE_ARRAY, D::BinaryView) => Ok(chunk(pages, rows, nullable, Views::new(false))),
        (P::BYTE_ARRAY, D::Decimal32(_, _)) => fixed!(ByteDecimal::<i32>::new(), Decimal32Type),
        (P::BYTE_ARRAY, D::Decimal64(_, _)) => fixed!(ByteDecimal::<i64>::new(), Decimal64Type),
        (P::BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(ByteDecimal::<i128>::new(), Decimal128Type)
        }
        (P::BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(ByteDecimal::<i256>::new(), Decimal256Type)
        }

        (P::FIXED_LEN_BYTE_ARRAY, D::FixedSizeBinary(w))
            if usize::try_from(*w).ok() == width().ok() =>
        {
            Ok(chunk(pages, rows, nullable, FixedBinary::new(width()?)))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Float16) if width()? == 2 => {
            fixed!(Native::<u16>::new(), Float16Type)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(FlbaDecimal::<i32>::new(width()?), Decimal32Type)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(FlbaDecimal::<i64>::new(width()?), Decimal64Type)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(FlbaDecimal::<i128>::new(width()?), Decimal128Type)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(FlbaDecimal::<i256>::new(width()?), Decimal256Type)
        }
        // Months, days and milliseconds, little-endian, as arrow-rs reads
        // them (as `i32`)
        (P::FIXED_LEN_BYTE_ARRAY, D::Interval(unit)) if width()? == 12 => match unit {
            IntervalUnit::YearMonth => fixed!(
                FixedMap::<12, _>(|b: [u8; 12]| interval_parts(b).0),
                IntervalYearMonthType
            ),
            IntervalUnit::DayTime => fixed!(
                FixedMap::<12, _>(|b: [u8; 12]| {
                    let (_, days, millis) = interval_parts(b);
                    IntervalDayTime::new(days, millis)
                }),
                IntervalDayTimeType
            ),
            IntervalUnit::MonthDayNano => fixed!(
                FixedMap::<12, _>(|b: [u8; 12]| {
                    let (months, days, millis) = interval_parts(b);
                    IntervalMonthDayNano::new(months, days, i64::from(millis) * 1_000_000)
                }),
                IntervalMonthDayNanoType
            ),
        },

        _ => Err(ParquetError::General(format!(
            "cannot read the {physical} column {} as {target}",
            column.path().parts().join(".")
        ))),
    }
}

/// The INT96 decoding of timestamps in `unit`.
fn int96_unit(unit: TimeUnit) -> Int96Unit {
    match unit {
        TimeUnit::Second => Int96Unit::Second,
        TimeUnit::Millisecond => Int96Unit::Millisecond,
        TimeUnit::Microsecond => Int96Unit::Microsecond,
        TimeUnit::Nanosecond => Int96Unit::Nanosecond,
    }
}

/// The months, days and milliseconds of a Parquet `INTERVAL`.
#[inline(always)]
fn interval_parts(b: [u8; 12]) -> (i32, i32, i32) {
    let [m0, m1, m2, m3, d0, d1, d2, d3, s0, s1, s2, s3] = b;
    (
        i32::from_le_bytes([m0, m1, m2, m3]),
        i32::from_le_bytes([d0, d1, d2, d3]),
        i32::from_le_bytes([s0, s1, s2, s3]),
    )
}

/// The chunk reader of a primitive array of `A`, whose values `kind`
/// decodes.
fn fixed<K: Plain, A: ArrowPrimitiveType>(
    pages: Pages,
    rows: u64,
    nullable: bool,
    kind: K,
    target: &DataType,
) -> Result<Box<dyn ChunkDecode>> {
    Ok(chunk(
        pages,
        rows,
        nullable,
        Fixed::<K, A>::try_new(kind, target)?,
    ))
}
