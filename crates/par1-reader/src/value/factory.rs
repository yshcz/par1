//! Chunk configuration ([`ChunkMeta`], [`ChunkOptions`], [`Utf8Mode`]),
//! page-stream construction helpers, and [`build_decoder`], which maps
//! `(PhysicalType, IrType)` pairs to boxed [`DynValueDecoder`]
//! implementations.

use std::collections::VecDeque;
use std::sync::Arc;

use bytes::Bytes;
use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunkRef;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{CompressionCodec, PhysicalType};
use par1_ir::column::{DayTime as IrDayTime, Int256, IrBuf, IrData, MonthDayNano};
use par1_ir::schema::{IntervalUnit, IrType, TimeUnit};
use par1_kernel::plain::decode::{Int96Unit, MAX_DECIMAL_LEN};

use crate::metadata::validate::ValidatedOffsetIndex;
use crate::page::{PagePool, Pages, SharedPageCache, SparsePage};

use super::bytes::{LossyOffsets, LossyViews, Offsets, Views};
use super::dict::{DictFamily, KeyBuf};
use super::fixed::{
    Bool, ByteDecimal, Cast, DayTime, Fixed, FixedBinary, FixedMap, FlbaDecimal, Int96, NarrowI32,
    NarrowI64, NarrowInterval, Native, YearMonth, interval_parts, reinterpret_storage,
};
use super::{DynValueDecoder, NullValues};

/// How strings are checked: the values of a column read as `Utf8`,
/// `LargeUtf8`, `Utf8View` or a dictionary of them, in every encoding. An
/// Arrow string array never holds invalid UTF-8.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Utf8Mode {
    /// Invalid UTF-8 is an error.
    #[default]
    Strict,
    /// Every maximal invalid sequence of a value becomes U+FFFD, as
    /// `String::from_utf8_lossy` does. Valid values cost what they cost in
    /// [`Self::Strict`]: only the values of a read that fails the check are
    /// replaced, the other ones are kept as they are. A value of a
    /// `DELTA_BYTE_ARRAY` page is checked and replaced whole, with the
    /// prefix it shares with the value before as stored. Replacement makes
    /// values longer: they count against the byte budget of a batch (at
    /// most 2 GiB of values) at their length once replaced, and a batch of
    /// a flat column that reaches it ends early, as in [`Self::Strict`].
    Replace,
}

/// What the footer says about a column chunk, as the reader uses it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkMeta {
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

impl ChunkMeta {
    /// The chunk of `meta`, whose bytes start at `file_offset` in the file,
    /// of a row group of as many rows as it has values (see
    /// [`Self::with_rows`]). A negative count of values is an error.
    ///
    /// The sizes of the footer are not used: the writer of the file wrote
    /// them too, and the bound on a page is [`ChunkOptions::max_page_size`].
    pub(crate) fn from_metadata(meta: ColumnChunkRef<'_>, file_offset: u64) -> Result<Self> {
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
    /// a mismatch is [`ParquetError::ChecksumMismatch`]. Pages skipped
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

/// Opens a contiguous [`Pages`] cursor for `data` with `chunk` and `options`.
pub(crate) fn open_pages(data: Bytes, chunk: &ChunkMeta, options: &ChunkOptions) -> Result<Pages> {
    let mut pages = Pages::try_new(
        data,
        chunk.file_offset,
        chunk.num_values,
        chunk.codec,
        options.max_page_size,
        options.verify_checksums,
    )?
    .with_v2_always_compressed(options.v2_always_compressed);
    if let Some(pool) = &options.page_pool {
        pages = pages.with_page_pool(Arc::clone(pool));
    }
    if let Some((cache, leaf)) = &options.shared_pages {
        pages = pages.with_shared_pages(Arc::clone(cache), *leaf);
    }
    if let Some(oi) = &options.offset_index {
        pages = pages.with_offset_index(oi.clone());
    }
    Ok(pages)
}

/// Opens a sparse [`Pages`] cursor for `dict_prefix` and `sparse_pages`.
pub(crate) fn open_sparse_pages(
    dict_prefix: Option<(Bytes, u64)>,
    sparse_pages: VecDeque<SparsePage>,
    chunk: &ChunkMeta,
    options: &ChunkOptions,
) -> Result<Pages> {
    let mut pages = Pages::try_new_sparse(
        dict_prefix,
        sparse_pages,
        chunk.codec,
        options.max_page_size,
        options.verify_checksums,
    )?
    .with_v2_always_compressed(options.v2_always_compressed);
    if let Some(pool) = &options.page_pool {
        pages = pages.with_page_pool(Arc::clone(pool));
    }
    if let Some((cache, leaf)) = &options.shared_pages {
        pages = pages.with_shared_pages(Arc::clone(cache), *leaf);
    }
    Ok(pages)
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
        ($kind:expr, $layout:ident) => {
            Ok(Some(Box::new(Fixed::new($kind, IrData::$layout))))
        };
    }

    let physical = column.physical_type();
    // The column and the target, for the errors of checked conversions
    let what =
        || -> Arc<str> { format!("column {} as {target}", column.path().parts().join(".")).into() };
    let width = || match column.type_length() {
        Some(w) if w > 0 => Ok(w as usize),
        w => Err(ParquetError::general_fmt(format_args!(
            "FIXED_LEN_BYTE_ARRAY column of length {w:?}"
        ))),
    };

    // No writer writes a decimal of more bytes, and a reader that took one
    // would convert values of any length
    let decimal_width = || match width()? {
        w if w > MAX_DECIMAL_LEN => Err(ParquetError::general_fmt(format_args!(
            "{}: a FIXED_LEN_BYTE_ARRAY decimal of {w} bytes, more than the \
             {MAX_DECIMAL_LEN} a decimal may take",
            what()
        ))),
        w => Ok(w),
    };

    match (physical, target) {
        (_, D::Null) => Ok(None),
        (_, D::Dictionary(key, value)) => {
            let what = what();
            let Some(keys) = KeyBuf::new(key) else {
                return Err(ParquetError::general_fmt(format_args!(
                    "cannot read {what}: {key} is not a dictionary key type"
                )));
            };
            if matches!(value.as_ref(), D::Dictionary(..)) {
                return Err(ParquetError::general_fmt(format_args!(
                    "cannot read {what}: its values are a dictionary"
                )));
            }
            let inner = build_decoder(column, value, utf8, None, short_reads, page_pool)?
                .unwrap_or_else(|| Box::new(NullValues));
            Ok(Some(Box::new(DictFamily::new(
                inner,
                keys,
                value.as_ref().clone(),
                short_reads,
                what,
            ))))
        }

        (P::BOOLEAN, D::Boolean) => Ok(Some(Box::new(Bool::new()))),

        (
            P::INT32,
            D::Int32
            | D::Date32
            | D::Time32(TimeUnit::Second | TimeUnit::Millisecond)
            | D::Decimal32(..),
        ) => fixed!(Native::<i32>::new(), Int32),
        (P::INT32, D::UInt32) => Ok(Some(Box::new(Fixed::new(Native::<i32>::new(), |s| {
            IrData::UInt32(reinterpret_storage(s))
        })))),
        (P::INT32, D::Int8) => Ok(Some(Box::new(Fixed::new(NarrowI32::<u8>::new(), |s| {
            IrData::Int8(reinterpret_storage(s))
        })))),
        (P::INT32, D::Int16) => Ok(Some(Box::new(Fixed::new(NarrowI32::<u16>::new(), |s| {
            IrData::Int16(reinterpret_storage(s))
        })))),
        (P::INT32, D::UInt8) => fixed!(NarrowI32::<u8>::new(), UInt8),
        (P::INT32, D::UInt16) => fixed!(NarrowI32::<u16>::new(), UInt16),
        (P::INT32, D::Int64 | D::Timestamp(..) | D::Decimal64(..)) => {
            fixed!(Cast::new(|v: i32| i64::from(v)), Int64)
        }
        (P::INT32, D::Date64) => fixed!(Cast::new(|v: i32| i64::from(v) * 86_400_000), Int64),
        (P::INT32, D::Decimal128(..)) => fixed!(Cast::new(|v: i32| i128::from(v)), Int128),
        (P::INT32, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i32| Int256::from_i128(v.into())), Int256)
        }

        (
            P::INT64,
            D::Int64
            | D::Date64
            | D::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
            | D::Timestamp(..)
            | D::Duration(_)
            | D::Decimal64(..),
        ) => fixed!(Native::<i64>::new(), Int64),
        (P::INT64, D::UInt64) => Ok(Some(Box::new(Fixed::new(Native::<i64>::new(), |s| {
            IrData::UInt64(reinterpret_storage(s))
        })))),
        (P::INT64, D::Decimal32(..)) => fixed!(NarrowI64::new(what()), Int32),
        (P::INT64, D::Decimal128(..)) => fixed!(Cast::new(|v: i64| i128::from(v)), Int128),
        (P::INT64, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i64| Int256::from_i128(v.into())), Int256)
        }

        (P::INT96, D::Timestamp(unit, _)) => fixed!(Int96(int96_unit(*unit)), Int64),

        (P::FLOAT, D::Float32) => Ok(Some(Box::new(Fixed::new(Native::<i32>::bss_only(), |s| {
            IrData::Float32(reinterpret_storage(s))
        })))),
        (P::DOUBLE, D::Float64) => Ok(Some(Box::new(Fixed::new(Native::<i64>::bss_only(), |s| {
            IrData::Float64(reinterpret_storage(s))
        })))),

        (P::BYTE_ARRAY, D::Utf8) => Ok(Some(match utf8 {
            Utf8Mode::Strict => Box::new(match max_batch_bytes {
                Some(limit) => Offsets::<i32>::with_max_bytes(true, limit),
                None => Offsets::<i32>::new(true),
            }),
            Utf8Mode::Replace => Box::new(match max_batch_bytes {
                Some(limit) => LossyOffsets::<i32>::with_max_bytes(limit),
                None => LossyOffsets::<i32>::new(),
            }),
        })),
        (P::BYTE_ARRAY, D::LargeUtf8) => Ok(Some(match utf8 {
            Utf8Mode::Strict => Box::new(match max_batch_bytes {
                Some(limit) => Offsets::<i64>::with_max_bytes(true, limit),
                None => Offsets::<i64>::new(true),
            }),
            Utf8Mode::Replace => Box::new(match max_batch_bytes {
                Some(limit) => LossyOffsets::<i64>::with_max_bytes(limit),
                None => LossyOffsets::<i64>::new(),
            }),
        })),
        (P::BYTE_ARRAY, D::Binary) => Ok(Some(Box::new(match max_batch_bytes {
            Some(limit) => Offsets::<i32>::with_max_bytes(false, limit),
            None => Offsets::<i32>::new(false),
        }))),
        (P::BYTE_ARRAY, D::LargeBinary) => Ok(Some(Box::new(match max_batch_bytes {
            Some(limit) => Offsets::<i64>::with_max_bytes(false, limit),
            None => Offsets::<i64>::new(false),
        }))),
        (P::BYTE_ARRAY, D::Utf8View) => Ok(Some(match utf8 {
            Utf8Mode::Strict => Box::new(
                match max_batch_bytes {
                    Some(limit) => Views::with_max_built(true, limit.min(MAX_PAGE_LEN)),
                    None => Views::new(true),
                }
                .with_page_pool(page_pool),
            ),
            Utf8Mode::Replace => Box::new(match max_batch_bytes {
                Some(limit) => LossyViews::with_max_built(limit.min(MAX_PAGE_LEN)),
                None => LossyViews::new(),
            }),
        })),
        (P::BYTE_ARRAY, D::BinaryView) => Ok(Some(Box::new(
            match max_batch_bytes {
                Some(limit) => Views::with_max_built(false, limit.min(MAX_PAGE_LEN)),
                None => Views::new(false),
            }
            .with_page_pool(page_pool),
        ))),
        (P::BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(ByteDecimal::<i32>::new(what()), Int32)
        }
        (P::BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(ByteDecimal::<i64>::new(what()), Int64)
        }
        (P::BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(ByteDecimal::<i128>::new(what()), Int128)
        }
        (P::BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(ByteDecimal::<Int256>::new(what()), Int256)
        }

        (P::FIXED_LEN_BYTE_ARRAY, D::FixedSizeBinary(w))
            if usize::try_from(*w).ok() == width().ok() =>
        {
            Ok(Some(Box::new(match max_batch_bytes {
                Some(limit) => FixedBinary::with_max_bytes(width()?, limit),
                None => FixedBinary::new(width()?),
            })))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Uuid) if width().ok() == Some(16) => {
            Ok(Some(Box::new(match max_batch_bytes {
                Some(limit) => FixedBinary::with_max_bytes(16, limit),
                None => FixedBinary::new(16),
            })))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Float16) if width()? == 2 => {
            fixed!(Native::<u16>::new(), UInt16)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(FlbaDecimal::<i32>::new(decimal_width()?, what()), Int32)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(FlbaDecimal::<i64>::new(decimal_width()?, what()), Int64)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(FlbaDecimal::<i128>::new(decimal_width()?, what()), Int128)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(FlbaDecimal::<Int256>::new(decimal_width()?, what()), Int256)
        }
        // Months, days and milliseconds, little-endian, as arrow-rs reads
        // them (as `i32`); `YearMonth` and `DayTime` fail on a value whose
        // other parts are not zero
        (P::FIXED_LEN_BYTE_ARRAY, D::Interval(unit)) if width()? == 12 => match unit {
            IntervalUnit::YearMonth => fixed!(NarrowInterval::<YearMonth>::new(what()), Int32),
            IntervalUnit::DayTime => Ok(Some(Box::new(Fixed::new(
                NarrowInterval::<DayTime>::new(what()),
                |s| {
                    let Ok(v) = s.try_into_vec() else {
                        unreachable!("interval decoder never yields zero-copy storage")
                    };
                    IrData::DayTime(IrBuf::from_vec(
                        v.into_iter()
                            .map(|bits| {
                                let u = bits.cast_unsigned();
                                IrDayTime {
                                    days: (u as u32).cast_signed(),
                                    milliseconds: ((u >> 32) as u32).cast_signed(),
                                }
                            })
                            .collect(),
                    ))
                },
            )))),
            IntervalUnit::MonthDayNano => Ok(Some(Box::new(Fixed::new(
                FixedMap::<12, _>(|b: [u8; 12]| {
                    let (months, days, millis) = interval_parts(b);
                    let nanos = (i64::from(millis) * 1_000_000).cast_unsigned();
                    (u128::from(months.cast_unsigned())
                        | (u128::from(days.cast_unsigned()) << 32)
                        | (u128::from(nanos) << 64))
                        .cast_signed()
                }),
                |s| {
                    let Ok(v) = s.try_into_vec() else {
                        unreachable!("interval decoder never yields zero-copy storage")
                    };
                    IrData::MonthDayNano(IrBuf::from_vec(
                        v.into_iter()
                            .map(|bits| {
                                let u = bits.cast_unsigned();
                                MonthDayNano {
                                    months: (u as u32).cast_signed(),
                                    days: ((u >> 32) as u32).cast_signed(),
                                    nanoseconds: ((u >> 64) as u64).cast_signed(),
                                }
                            })
                            .collect(),
                    ))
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
