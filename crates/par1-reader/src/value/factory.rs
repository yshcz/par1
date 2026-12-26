//! Chunk configuration ([`ChunkDecodeInfo`], [`ChunkOptions`], [`Utf8Mode`]),
//! page-stream construction helpers, and [`build_decoder`], which maps
//! `(PhysicalType, IrType)` pairs to boxed [`DynValueDecoder`]
//! implementations.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;

use bytes::Bytes;
use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunk;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{CompressionCodec, PhysicalType};
use par1_ir::buffer::RawBuf;
use par1_ir::column::{DayTime as IrDayTime, Int256, IrBuf, MonthDayNano, Scalar};
use par1_ir::schema::{BinaryLayout, IntervalUnit, IrType, TimeUnit};
use par1_kernel::plain::decode::{Int96Unit, MAX_DECIMAL_LEN};

use crate::file::validate::ValidatedOffsetIndex;
use crate::page::{PagePool, Pages, SharedPageCache, SparsePage};
pub(crate) use crate::settings::Utf8Mode;

use super::bytes::{ByteOffset, Offsets, Utf8Policy, Views};
use super::dict::{DictFamily, KeyBuf};
use super::fixed::{
    Bool, ByteDecimal, Cast, DayTime, Fixed, FixedBinary, FixedMap, FlbaDecimal, Int96, NarrowI32,
    NarrowI64, NarrowInterval, Native, YearMonth, interval_words,
};
use super::{DynValueDecoder, NullValues};

/// Fixed-width `PLAIN` physical/target pair shared between [`build_decoder`]
/// and raw-buffer primitive filter offload in [`crate::page_filter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlainFixedKind {
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    I32ToI16,
    I32ToU16,
    I32ToI8,
    I32ToU8,
}

impl PlainFixedKind {
    /// Returns the raw-buffer fixed `PLAIN` kind for `(physical, target)`, or
    /// `None` if the column uses widening/checked conversion, variable bytes,
    /// booleans, decimals from `INT64`/`FLBA`, or dictionaries.
    pub(crate) fn from_column(physical: PhysicalType, target: &IrType) -> Option<Self> {
        use IrType as D;
        use PhysicalType as P;
        match (physical, target) {
            (
                P::INT32,
                D::Int32
                | D::Date32
                | D::Time32(TimeUnit::Second | TimeUnit::Millisecond)
                | D::Decimal32(..),
            ) => Some(Self::I32),
            (P::INT32, D::UInt32) => Some(Self::U32),
            (P::INT32, D::Int16) => Some(Self::I32ToI16),
            (P::INT32, D::UInt16) => Some(Self::I32ToU16),
            (P::INT32, D::Int8) => Some(Self::I32ToI8),
            (P::INT32, D::UInt8) => Some(Self::I32ToU8),
            (
                P::INT64,
                D::Int64
                | D::Date64
                | D::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
                | D::Timestamp(..)
                | D::Duration(_)
                | D::Decimal64(..),
            ) => Some(Self::I64),
            (P::INT64, D::UInt64) => Some(Self::U64),
            (P::FLOAT, D::Float32) => Some(Self::F32),
            (P::DOUBLE, D::Float64) => Some(Self::F64),
            _ => None,
        }
    }
}

/// What the footer says about a column chunk, as the reader uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkDecodeInfo {
    /// The codec of the pages.
    pub(crate) codec: CompressionCodec,
    /// The number of values (levels) of the chunk, nulls included: for a
    /// flat column, its rows. The data pages must hold at least this many;
    /// the reader stops there.
    pub(crate) num_values: u64,
    /// The rows of the row group: a leaf of a nested field must hold that
    /// many, no fewer and no more. Not used for a flat column.
    pub(crate) num_rows: u64,
    /// The file offset of the first byte of the chunk, for errors.
    pub(crate) file_offset: u64,
}

impl ChunkDecodeInfo {
    /// The chunk of `meta`, whose bytes start at `file_offset` in the file,
    /// of a row group of as many rows as it has values (see
    /// [`Self::with_rows`]). A negative count of values is an error.
    ///
    /// The sizes of the footer are not used: the writer of the file wrote
    /// them too, and the bound on a page is [`ChunkOptions::max_page_size`].
    pub(crate) fn from_metadata<'a>(
        meta: impl Into<ColumnChunk<'a>>,
        file_offset: u64,
    ) -> Result<Self> {
        let meta = meta.into();
        let num_values = u64::try_from(meta.num_values()).map_err(|_| {
            ParquetError::general_fmt(format_args!(
                "column chunk with {} values",
                meta.num_values()
            ))
        })?;
        Ok(Self {
            codec: meta.compression(),
            num_values,
            num_rows: num_values,
            file_offset,
        })
    }

    /// The chunk of a row group of `rows` rows; a negative count is an
    /// error.
    pub(crate) fn with_rows(self, rows: i64) -> Result<Self> {
        let num_rows = u64::try_from(rows)
            .map_err(|_| ParquetError::general_fmt(format_args!("row group with {rows} rows")))?;
        Ok(Self { num_rows, ..self })
    }
}

/// How a column chunk is read.
#[derive(Debug, Clone)]
pub(crate) struct ChunkOptions {
    /// Verify the CRC-32 of every page that has one before decoding it;
    /// a mismatch is
    /// [`ParquetErrorKind::ChecksumMismatch`](par1_format::errors::ParquetErrorKind::ChecksumMismatch).
    /// Pages skipped
    /// without being decoded are not verified.
    pub(crate) verify_checksums: bool,
    /// How strings are checked: invalid UTF-8 is an error, or is replaced
    /// (see [`Utf8Mode`]).
    pub(crate) utf8: Utf8Mode,
    /// The most bytes one page may make the reader allocate: a compressed
    /// page whose header claims a larger body is an error before anything
    /// is allocated for it. The default is [`MAX_PAGE_LEN`] (`i32::MAX`,
    /// the largest size a page header holds). Within it, the codecs of
    /// `par1-compress` reject a claim beyond what the compressed bytes can
    /// expand to.
    pub(crate) max_page_size: usize,
    /// The most estimated bytes one row of the nested columns of a read may
    /// take, across all their leaves (see `crate::nested` for the
    /// estimate): a batch holds at least one row, whatever its size, and a
    /// row past this is an error, before any of its values is decoded. The
    /// default is [`DEFAULT_MAX_ROW_BYTES`].
    pub(crate) max_row_bytes: usize,
    /// Decompress every Data Page v2 with the chunk's codec, whatever its
    /// `is_compressed` says: for a file of a writer that marks the pages it
    /// compresses as not compressed (parquet-cpp before Arrow 3.0,
    /// ARROW-10353, which `WriterVersion::marks_compressed_v2_pages_uncompressed`
    /// recognizes). Both settings are safe on any input. The default is
    /// false.
    pub(crate) v2_always_compressed: bool,
    /// Optional per-batch value byte limit for flat variable-length / fixed-size
    /// binary columns (`None` uses the format/array maximum).
    pub(crate) max_batch_bytes: Option<usize>,
    /// Optional reader-wide recycling pool for decompressed page buffers.
    pub(crate) page_pool: Option<Arc<PagePool>>,
    /// Optional row-group-scoped decompressed page cache for leaves shared
    /// between a decoupled `FilterOnly` column and an `OutputOnly` nested column.
    pub(crate) shared_pages: Option<(Arc<SharedPageCache>, usize)>,
    /// Optional validated `OffsetIndex` for contiguous chunks so skipped V1
    /// data pages can be bypassed without decompressing or decoding levels.
    pub(crate) offset_index: Option<ValidatedOffsetIndex>,
}

/// The default of [`ChunkOptions::max_row_bytes`]: 1 GiB.
pub(crate) const DEFAULT_MAX_ROW_BYTES: usize = 1 << 30;

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            verify_checksums: false,
            utf8: Utf8Mode::default(),
            max_page_size: MAX_PAGE_LEN,
            max_row_bytes: DEFAULT_MAX_ROW_BYTES,
            v2_always_compressed: false,
            max_batch_bytes: None,
            page_pool: None,
            shared_pages: None,
            offset_index: None,
        }
    }
}

fn configure_pages(mut pages: Pages, options: &ChunkOptions, with_offset_index: bool) -> Pages {
    pages = pages.with_v2_always_compressed(options.v2_always_compressed);
    if let Some(pool) = &options.page_pool {
        pages = pages.with_page_pool(Arc::clone(pool));
    }
    if let Some((cache, leaf)) = &options.shared_pages {
        pages = pages.with_shared_pages(Arc::clone(cache), *leaf);
    }
    if with_offset_index && let Some(oi) = &options.offset_index {
        pages = pages.with_offset_index(oi.clone());
    }
    pages
}

/// Opens a contiguous [`Pages`] cursor for `data` with `chunk` and `options`.
pub(crate) fn open_pages(
    data: Bytes,
    chunk: &ChunkDecodeInfo,
    options: &ChunkOptions,
) -> Result<Pages> {
    let pages = Pages::try_new(
        data,
        chunk.file_offset,
        chunk.num_values,
        chunk.codec,
        options.max_page_size,
        options.verify_checksums,
    )?;
    Ok(configure_pages(pages, options, true))
}

/// Opens a sparse [`Pages`] cursor for `dict_prefix` and `sparse_pages`.
pub(crate) fn open_sparse_pages(
    dict_prefix: Option<(Bytes, u64)>,
    sparse_pages: VecDeque<SparsePage>,
    chunk: &ChunkDecodeInfo,
    options: &ChunkOptions,
) -> Result<Pages> {
    let pages = Pages::try_new_sparse(
        dict_prefix,
        sparse_pages,
        chunk.codec,
        options.max_page_size,
        options.verify_checksums,
    )?;
    Ok(configure_pages(pages, options, false))
}

fn offsets_dec<O: ByteOffset>(
    utf8: bool,
    mode: Utf8Mode,
    max_batch_bytes: Option<usize>,
) -> Box<dyn DynValueDecoder> {
    let policy = Utf8Policy::from_mode(utf8, mode);
    Box::new(match max_batch_bytes {
        Some(limit) => Offsets::<O>::with_max_bytes(policy, limit),
        None => Offsets::<O>::new(policy),
    })
}

fn views_dec(
    utf8: bool,
    mode: Utf8Mode,
    max_batch_bytes: Option<usize>,
    page_pool: Option<Arc<PagePool>>,
) -> Box<dyn DynValueDecoder> {
    let policy = Utf8Policy::from_mode(utf8, mode);
    let capped = max_batch_bytes.map(|limit| limit.min(MAX_PAGE_LEN));
    Box::new(
        match capped {
            Some(limit) => Views::with_max_built(policy, limit),
            None => Views::new(policy),
        }
        .with_page_pool(page_pool),
    )
}

fn fixed_binary_dec(
    width: NonZeroUsize,
    target: IrType,
    max_batch_bytes: Option<usize>,
) -> Box<dyn DynValueDecoder> {
    Box::new(match max_batch_bytes {
        Some(limit) => FixedBinary::with_max_bytes(width, target, limit),
        None => FixedBinary::new(width, target),
    })
}

fn map_fixed_storage<T: Scalar, U: Scalar>(storage: IrBuf<T>, map: impl FnMut(T) -> U) -> RawBuf {
    let Ok(v) = storage.try_into_vec() else {
        unreachable!("interval decoder never yields zero-copy storage")
    };
    RawBuf::from_vec(v.into_iter().map(map).collect::<Vec<_>>())
}

/// Builds the boxed [`DynValueDecoder`] for leaf `column` into `target`, with
/// strings checked as `utf8` says. Returns `Ok(None)` for [`IrType::Null`].
pub(crate) fn build_decoder(
    column: &ColumnDescriptor,
    target: &IrType,
    utf8: Utf8Mode,
    max_batch_bytes: Option<usize>,
    short_reads: bool,
    page_pool: Option<Arc<PagePool>>,
) -> Result<Option<Box<dyn DynValueDecoder>>> {
    use IrType as D;
    use PhysicalType as P;

    macro_rules! fixed {
        ($kind:expr) => {
            Ok(Some(Box::new(Fixed::new(
                $kind,
                target.clone(),
                IrBuf::into_raw,
            ))))
        };
    }

    let physical = column.physical_type();
    // The column and the target, for the errors of checked conversions
    let what =
        || -> Arc<str> { format!("column {} as {target}", column.path().parts().join(".")).into() };
    let width = || match column
        .type_length()
        .and_then(|w| usize::try_from(w).ok())
        .and_then(NonZeroUsize::new)
    {
        Some(w) => Ok(w),
        None => Err(ParquetError::general_fmt(format_args!(
            "FIXED_LEN_BYTE_ARRAY column of length {:?}",
            column.type_length()
        ))),
    };

    // No writer writes a decimal of more bytes, and a reader that took one
    // would convert values of any length
    let decimal_width = || match width()?.get() {
        w if w > MAX_DECIMAL_LEN => Err(ParquetError::general_fmt(format_args!(
            "{}: a FIXED_LEN_BYTE_ARRAY decimal of {w} bytes, more than the \
             {MAX_DECIMAL_LEN} a decimal may take",
            what()
        ))),
        w => Ok(w),
    };

    if let Some(kind) = PlainFixedKind::from_column(physical, target) {
        return match kind {
            PlainFixedKind::I32 | PlainFixedKind::U32 => fixed!(Native::<i32>::new()),
            PlainFixedKind::I32ToI8 | PlainFixedKind::I32ToU8 => fixed!(NarrowI32::<u8>::new()),
            PlainFixedKind::I32ToI16 | PlainFixedKind::I32ToU16 => fixed!(NarrowI32::<u16>::new()),
            PlainFixedKind::I64 | PlainFixedKind::U64 => fixed!(Native::<i64>::new()),
            PlainFixedKind::F32 => fixed!(Native::<i32>::bss_only()),
            PlainFixedKind::F64 => fixed!(Native::<i64>::bss_only()),
        };
    }

    match (physical, target) {
        (_, D::Null) => Ok(None),
        (_, D::Dict { key, value, .. }) => {
            let what = what();
            let keys = KeyBuf::from_dict_key(*key);
            if matches!(value.as_ref(), D::Dict { .. }) {
                return Err(ParquetError::general_fmt(format_args!(
                    "cannot read {what}: its values are a dictionary"
                )));
            }
            let inner = build_decoder(column, value, utf8, None, short_reads, page_pool)?
                .unwrap_or_else(|| Box::new(NullValues::default()));
            Ok(Some(Box::new(DictFamily::new(
                inner,
                keys,
                value.as_ref().clone(),
                short_reads,
                what,
            ))))
        }

        (P::BOOLEAN, D::Boolean) => Ok(Some(Box::new(Bool::new()))),

        (P::INT32, D::Int64 | D::Timestamp(..) | D::Decimal64(..)) => {
            fixed!(Cast::new(|v: i32| i64::from(v)))
        }
        (P::INT32, D::Date64) => fixed!(Cast::new(|v: i32| i64::from(v) * 86_400_000)),
        (P::INT32, D::Decimal128(..)) => fixed!(Cast::new(|v: i32| i128::from(v))),
        (P::INT32, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i32| Int256::from_i128(v.into())))
        }

        (P::INT64, D::Decimal32(..)) => fixed!(NarrowI64::new(what())),
        (P::INT64, D::Decimal128(..)) => fixed!(Cast::new(|v: i64| i128::from(v))),
        (P::INT64, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i64| Int256::from_i128(v.into())))
        }

        (P::INT96, D::Timestamp(unit, _)) => fixed!(Int96(int96_unit(*unit))),

        (P::BYTE_ARRAY, D::Utf8) => Ok(Some(offsets_dec::<i32>(true, utf8, max_batch_bytes))),
        (P::BYTE_ARRAY, D::LargeUtf8) => Ok(Some(offsets_dec::<i64>(true, utf8, max_batch_bytes))),
        (
            P::BYTE_ARRAY,
            D::Binary
            | D::Geometry(BinaryLayout::Binary, _)
            | D::Geography(BinaryLayout::Binary, _),
        ) => Ok(Some(offsets_dec::<i32>(
            false,
            Utf8Mode::Strict,
            max_batch_bytes,
        ))),
        (
            P::BYTE_ARRAY,
            D::LargeBinary
            | D::Geometry(BinaryLayout::LargeBinary, _)
            | D::Geography(BinaryLayout::LargeBinary, _),
        ) => Ok(Some(offsets_dec::<i64>(
            false,
            Utf8Mode::Strict,
            max_batch_bytes,
        ))),
        (P::BYTE_ARRAY, D::Utf8View) => Ok(Some(views_dec(true, utf8, max_batch_bytes, page_pool))),
        (
            P::BYTE_ARRAY,
            D::BinaryView
            | D::Geometry(BinaryLayout::BinaryView, _)
            | D::Geography(BinaryLayout::BinaryView, _),
        ) => Ok(Some(views_dec(
            false,
            Utf8Mode::Strict,
            max_batch_bytes,
            page_pool,
        ))),
        (P::BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(ByteDecimal::<i32>::new(what()))
        }
        (P::BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(ByteDecimal::<i64>::new(what()))
        }
        (P::BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(ByteDecimal::<i128>::new(what()))
        }
        (P::BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(ByteDecimal::<Int256>::new(what()))
        }

        (P::FIXED_LEN_BYTE_ARRAY, D::FixedSizeBinary(w))
            if width().is_ok_and(|len| len.get() == *w as usize) =>
        {
            Ok(Some(fixed_binary_dec(
                width()?,
                target.clone(),
                max_batch_bytes,
            )))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Uuid) if width().is_ok_and(|len| len.get() == 16) => {
            Ok(Some(fixed_binary_dec(
                const { NonZeroUsize::new(16).unwrap() },
                D::Uuid,
                max_batch_bytes,
            )))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Float16) if width()?.get() == 2 => {
            fixed!(Native::<u16>::new())
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(FlbaDecimal::<i32>::new(decimal_width()?, what()))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(FlbaDecimal::<i64>::new(decimal_width()?, what()))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(FlbaDecimal::<i128>::new(decimal_width()?, what()))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(FlbaDecimal::<Int256>::new(decimal_width()?, what()))
        }
        // Months, days and milliseconds, little-endian. Per the Parquet spec,
        // `INTERVAL` stores three unsigned 32-bit integers: `MonthDayNano`
        // widens `milliseconds` as unsigned `u32` so durations in
        // `2^31..=u32::MAX` ms remain positive nanoseconds (`u32::MAX * 1e6 <
        // i64::MAX`), while explicit `YearMonth` and `DayTime` targets keep
        // the 32-bit signed Arrow layout (as arrow-rs reads them) and fail on
        // a value whose dropped parts are not zero.
        (P::FIXED_LEN_BYTE_ARRAY, D::Interval(unit)) if width()?.get() == 12 => match unit {
            IntervalUnit::YearMonth => fixed!(NarrowInterval::<YearMonth>::new(what())),
            IntervalUnit::DayTime => Ok(Some(Box::new(Fixed::new(
                NarrowInterval::<DayTime>::new(what()),
                target.clone(),
                |s| {
                    map_fixed_storage(s, |bits: i64| {
                        let u = bits.cast_unsigned();
                        IrDayTime {
                            days: (u as u32).cast_signed(),
                            milliseconds: ((u >> 32) as u32).cast_signed(),
                        }
                    })
                },
            )))),
            IntervalUnit::MonthDayNano => Ok(Some(Box::new(Fixed::new(
                FixedMap::<12, _>(|b: [u8; 12]| {
                    let (months, days, millis) = interval_words(b);
                    let nanos = u64::from(millis) * 1_000_000;
                    (u128::from(months) | (u128::from(days) << 32) | (u128::from(nanos) << 64))
                        .cast_signed()
                }),
                target.clone(),
                |s| {
                    map_fixed_storage(s, |bits: i128| {
                        let u = bits.cast_unsigned();
                        MonthDayNano {
                            months: (u as u32).cast_signed(),
                            days: ((u >> 32) as u32).cast_signed(),
                            nanoseconds: ((u >> 64) as u64).cast_signed(),
                        }
                    })
                },
            )))),
        },

        _ => Err(ParquetError::general_fmt(format_args!(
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
