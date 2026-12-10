//! Decoding a column chunk into native buffers: [`FlatLeafDecoder`] and
//! [`NestedLeafDecoder`].
//!
//! The reader walks the pages of a chunk held in memory ([`page`]), decodes
//! the definition levels and the values of each data page straight into the
//! buffers of the batch being built ([`value`]), with one [`ValueDecoder`]
//! implementation per storage family ([`fixed`](mod@fixed), [`bytes`],
//! and [`dict`] around another for dictionaries), and returns an
//! [`IrColumn`].
//!
//! A flat leaf (no repetition, maximum definition level up to `u8::MAX`) is
//! read by a [`FlatLeafDecoder`] ([`flat_leaf`]) into a column; a leaf of
//! a nested field by a [`NestedLeafDecoder`] ([`nested_leaf`]) into its
//! levels and value slots, from which `crate::nested` assembles
//! the field. Both read every encoding
//! of values the format defines for the physical type of the column but
//! ALP: PLAIN, dictionary (`PLAIN_DICTIONARY`, `RLE_DICTIONARY`), boolean
//! `RLE`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`,
//! `DELTA_BYTE_ARRAY` and `BYTE_STREAM_SPLIT`, mixed freely in a chunk,
//! into every target the column can be read as, including dictionary
//! targets. ALP and decoding a physical boolean dictionary page are
//! [`ParquetError::NYI`]; an encoding the
//! format does not allow for the physical type is an error of the file.

mod bytes;
mod dict;
mod fixed;
mod flat_leaf;
mod nested_leaf;
mod page;
mod value;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
use arrow_array::ArrayRef;
#[cfg(test)]
use par1_arrow::convert::ArrowColumnConverter;
use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ColumnChunkMetaData;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{CompressionCodec, Type as PhysicalType};
use par1_ir::column::{ColumnData, Int256, MonthDayNano};
use par1_ir::schema::{DataType, IntervalUnit, TimeUnit};
use par1_ir::{Bitmap, IrColumn};
use par1_kernel::plain::decode::{Int96Unit, MAX_DECIMAL_LEN};

use bytes::{LossyOffsets, LossyViews, Offsets, Views};
use dict::{DictFamily, KeyBuf};
use fixed::{
    Bool, ByteDecimal, Cast, DayTime, Fixed, FixedBinary, FixedMap, FlbaDecimal, Int96, NarrowI32,
    NarrowI64, NarrowInterval, Native, YearMonth, interval_parts,
};
pub(crate) use flat_leaf::{
    DictEvalMode, DictFilterKey, DictFilterOutcome as IrDictFilterOutcome, PlainEvalMode,
    PlainFixedKind, RawDictBytesMode,
};

use flat_leaf::{FlatLeaf, FlatLeafDecode, NullFlatLeaf};
pub(crate) use nested_leaf::{LeafBatch, LeafLevels, LeafShape, LevelCost, Limit};
use nested_leaf::{NestedLeaf, NestedLeafDecode};
#[cfg(test)]
pub(crate) use nested_leaf::{PAGE_BYTES, ROW_END_BITS};
use page::Pages;
pub(crate) use page::{PageMetrics, PagePool, SharedPageCache, SparsePage};
use value::{DynValueDecoder, NullValues};

use crate::selection::WindowSelection;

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
    pub(crate) fn from_metadata(meta: &ColumnChunkMetaData, file_offset: u64) -> Result<Self> {
        let num_values = u64::try_from(meta.num_values).map_err(|_| {
            ParquetError::General(format!("column chunk with {} values", meta.num_values))
        })?;
        Ok(Self {
            codec: meta.compression,
            num_values,
            num_rows: num_values,
            file_offset,
        })
    }

    /// The chunk of a row group of `rows` rows; a negative count is an
    /// error.
    pub(crate) fn with_rows(self, rows: i64) -> Result<Self> {
        let num_rows = u64::try_from(rows)
            .map_err(|_| ParquetError::General(format!("row group with {rows} rows")))?;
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
    pub(crate) page_pool: Option<std::sync::Arc<PagePool>>,
    /// Optional row-group-scoped decompressed page cache for leaves shared
    /// between a decoupled `FilterOnly` column and an `OutputOnly` nested column.
    pub(crate) shared_pages: Option<(std::sync::Arc<SharedPageCache>, usize)>,
    /// Optional validated `OffsetIndex` for contiguous chunks so skipped V1
    /// data pages can be bypassed without decompressing or decoding levels.
    pub(crate) offset_index: Option<crate::metadata::validate::ValidatedOffsetIndex>,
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
/// For an Arrow dictionary target, the keys of a batch of dictionary-encoded
/// pages are their indices, and its values the dictionary page's, decoded
/// once and shared by the batches of the chunk; a batch of other pages
/// makes a dictionary of its distinct values (see `dict`). A batch holds the
/// rows of one of the two kinds, so it ends where they change.
///
/// Values follow the arrow-rs reader, but for an `INT96` timestamp that
/// the target unit cannot hold in an `i64` (for nanoseconds, outside
/// 1677-2262), which is an error here where arrow-rs wraps it to a wrong
/// value, and for the replacement of invalid UTF-8, which arrow-rs does
/// not do.
///
/// # Conversions
///
/// Every conversion of a stored value to a narrower one is exact for the
/// values a conforming file holds, or checked:
/// - `INT32` as `Int8`, `Int16`, `UInt8`, `UInt16` (the targets of the
///   `INT(8)` and `INT(16)` annotations, which promise values in range)
///   keeps the low bits of a value out of range, as arrow-rs and
///   parquet-cpp do;
/// - `INT64` as `Decimal32` (a `DECIMAL` of at most 9 digits) is an error
///   for a value outside `i32`, naming the column and the value;
/// - `FIXED_LEN_BYTE_ARRAY` and `BYTE_ARRAY` decimals wider than the
///   target are an error unless the extra bytes only extend the sign, and
///   a decimal of more than 64 bytes (twice a `Decimal256`, more than any
///   writer writes) is an error of the file: a `FIXED_LEN_BYTE_ARRAY`
///   column of that length when the reader is made, a `BYTE_ARRAY` value
///   when it is read (a dictionary entry when its page is decoded);
/// - `INT96` timestamps are an error outside the range of the unit (above);
///   in a unit coarser than nanoseconds they drop the nanoseconds below
///   it, truncated toward negative infinity (see `par1_arrow`'s
///   `LossyTarget`): as arrow-rs and Spark read them when the nanoseconds
///   of the day are not negative, as in a conforming file; they truncate
///   toward zero, so for a negative one par1 reads the earlier instant;
/// - `INTERVAL` as `YearMonth` or `DayTime` keeps only some of its parts:
///   a value whose other parts are not zero is an error that names the
///   column, the value and the part, when a read returns it (a value
///   skipped, or a dictionary entry that no row read selects, is no
///   error), and so for an `INT64` decimal read as `Decimal32` (above);
/// - the values of a batch read as an Arrow dictionary whose keys cannot
///   index them all are an error, never wrapped keys.
///
/// The others widen (`INT32` as `Date64` multiplies in `i64`, which holds
/// any product) or reinterpret the bits (`UINT_32`, `UINT_64`).
///
/// # Untrusted input
///
/// Page headers, sizes, counts, levels and indices are claims, checked
/// before anything is allocated or looped on: every error is a
/// [`ParquetError`], never a panic. The data pages must hold at least the
/// values of [`ChunkMeta::num_values`], and are read up to them: values
/// past them are ignored, the end of the bytes before them is an error.
/// After an error, or a panic of a call caught by the caller, the reader is
/// spent: any further call fails.
pub(crate) struct FlatLeafDecoder {
    inner: Box<dyn FlatLeafDecode>,
    data_type: DataType,
    /// For a `BYTE_ARRAY` column read as plain byte arrays (not a
    /// dictionary, nor strings whose invalid UTF-8 is replaced), whether its
    /// values are checked for UTF-8; `None` for any other column.
    plain_bytes: Option<bool>,
    /// For a `BYTE_ARRAY` column read as string/binary (or dictionary of them),
    /// the UTF-8 validation policy for raw-buffer `PLAIN` dictionary filtering.
    raw_dict_bytes: Option<RawDictBytesMode>,
    /// For a fixed-width primitive column (native `INT32`/`INT64`/`FLOAT`/
    /// `DOUBLE` or narrowed `INT32 -> i8/u8/i16/u16`), the raw-buffer `PLAIN`
    /// filter kind; `None` for any other column.
    plain_fixed: Option<PlainFixedKind>,
    #[cfg(test)]
    converter: ArrowColumnConverter,
    /// Set during a call, cleared when it succeeds.
    spent: bool,
}

impl std::fmt::Debug for FlatLeafDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatLeafDecoder")
            .field("data_type", &self.data_type)
            .field("rows_left", &self.inner.rows_left())
            .finish_non_exhaustive()
    }
}

impl FlatLeafDecoder {
    /// The reader of the chunk whose bytes are `data`, from its first page
    /// (the dictionary page, if any) to at least the end of its last data
    /// page, of the leaf `column`, into arrays of `data_type`.
    ///
    /// `data_type` is one the Parquet type of `column` reads as (see
    /// [`crate::schema`] for the mapping of accepted targets). The reader takes ownership of a decompressor for the
    /// chunk's codec.
    ///
    /// # Errors
    ///
    /// [`ParquetError::NYI`] for a repeated column (maximum repetition level
    /// above 0), a maximum definition level above `u8::MAX`, or a codec that is
    /// disabled or not implemented; [`ParquetError::General`] for a target
    /// the column cannot be read as (a dictionary of values it cannot be
    /// read as, of dictionaries, or of keys that are not integers too), a
    /// `FIXED_LEN_BYTE_ARRAY` without a positive length, or a
    /// `FIXED_LEN_BYTE_ARRAY` decimal of more than 64 bytes.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
            (0, Ok(def)) => def,
            (rep, _) => {
                return crate::nyi(format_args!(
                    "Reading column {} with maximum repetition level {rep} and definition level {}",
                    column.path().parts().join("."),
                    column.max_def_level()
                ));
            }
        };
        let pages = pages(data, chunk, options)?;
        let pool = pages.pool().cloned();
        let inner: Box<dyn FlatLeafDecode> = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => Box::new(FlatLeaf::from_boxed(
                pages,
                chunk.num_values,
                max_def,
                values,
            )),
            None => Box::new(NullFlatLeaf::new(pages, chunk.num_values)),
        };
        let mut reader = Self::from_inner(inner, data_type);
        reader.plain_bytes = plain_bytes(column, data_type, options.utf8);
        reader.raw_dict_bytes = raw_dict_bytes(column, data_type, options.utf8);
        reader.plain_fixed = PlainFixedKind::from_column(column.physical_type(), data_type);
        Ok(reader)
    }

    /// Creates a flat column reader backed by [`Pages::try_new_sparse`]. Additional
    /// pages can be pushed across windows via [`Self::push_sparse_pages`]
    /// without recreating the decoder or dropping boundary page state.
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: std::collections::VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
            (0, Ok(def)) => def,
            (rep, _) => {
                return crate::nyi(format_args!(
                    "Reading column {} with maximum repetition level {rep} and definition level {}",
                    column.path().parts().join("."),
                    column.max_def_level()
                ));
            }
        };
        let mut pages = Pages::try_new_sparse(
            dict_prefix,
            sparse_pages,
            chunk.codec,
            options.max_page_size,
            options.verify_checksums,
        )?
        .with_v2_always_compressed(options.v2_always_compressed);
        if let Some(pool) = &options.page_pool {
            pages = pages.with_page_pool(std::sync::Arc::clone(pool));
        }
        if let Some((cache, leaf)) = &options.shared_pages {
            pages = pages.with_shared_pages(std::sync::Arc::clone(cache), *leaf);
        }
        let pool = pages.pool().cloned();
        let inner: Box<dyn FlatLeafDecode> = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => Box::new(FlatLeaf::from_boxed(pages, chunk.num_rows, max_def, values)),
            None => Box::new(NullFlatLeaf::new(pages, chunk.num_rows)),
        };
        let mut reader = Self::from_inner(inner, data_type);
        reader.plain_bytes = plain_bytes(column, data_type, options.utf8);
        reader.raw_dict_bytes = raw_dict_bytes(column, data_type, options.utf8);
        reader.plain_fixed = PlainFixedKind::from_column(column.physical_type(), data_type);
        Ok(reader)
    }

    /// The reader of `inner`, into arrays of `data_type`.
    fn from_inner(inner: Box<dyn FlatLeafDecode>, data_type: &DataType) -> Self {
        Self {
            inner,
            data_type: data_type.clone(),
            plain_bytes: None,
            raw_dict_bytes: None,
            plain_fixed: None,
            #[cfg(test)]
            converter: ArrowColumnConverter::new(
                par1_arrow::convert::type_to_arrow(data_type)
                    .expect("decoder target has an Arrow representation"),
            ),
            spent: false,
        }
    }

    /// Runs `f` on the inner reader, unless the reader is spent: an error
    /// (or a panic) leaves the decoders at unspecified positions.
    fn guard<T>(
        &mut self,
        f: impl FnOnce(&mut dyn FlatLeafDecode, &DataType) -> Result<T>,
    ) -> Result<T> {
        if self.spent {
            return Err(ParquetError::General(
                "column chunk reader used after an error".to_string(),
            ));
        }
        self.spent = true;
        let r = f(self.inner.as_mut(), &self.data_type)?;
        self.spent = false;
        Ok(r)
    }

    /// Reads the next rows, at most `n`, as an array of the target type.
    ///
    /// `n` is the batch size: it bounds the memory of the batch, which the
    /// chunk's claims cannot (a few bytes of a page can stand for billions
    /// of nulls).
    ///
    /// Returns fewer than `n` rows only at the end of the chunk (an empty
    /// array once it is exhausted), when the next value would overflow the
    /// 32-bit offsets of a `Utf8` or `Binary` array, when the values of a
    /// `FixedSizeBinary` array would pass 2 GiB, when those of
    /// `DELTA_BYTE_ARRAY` pages in a `LargeUtf8` or `LargeBinary` array
    /// would (a value of a few bytes of such a page can repeat a long value
    /// before it), when strings whose invalid UTF-8 is replaced would pass
    /// 2 GiB once replaced (the values of a `Utf8` or `LargeUtf8` batch, the
    /// values copied to a `Utf8View` batch: those built from
    /// `DELTA_BYTE_ARRAY` pages and the replaced ones of more than 12
    /// bytes), or, for an Arrow dictionary, where the pages change from
    /// dictionary-encoded ones to others or back; the next read goes on
    /// from there.
    #[cfg(test)]
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let column = self.read_ir(n)?;
        self.adapt(column)
    }

    pub(crate) fn read_ir(&mut self, n: usize) -> Result<IrColumn> {
        self.guard(|inner, _| inner.read(n))
    }

    #[cfg(test)]
    fn adapt(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.spent = true;
        // SAFETY: leaf decoders validate UTF-8, offsets, view ranges and
        // dictionary keys before finishing, and count validity as they go.
        let array = unsafe { self.converter.convert_trusted(column) }?;
        self.spent = false;
        Ok(array)
    }

    /// Selectively reads `sel`, returning selected values and consumed rows.
    ///
    /// With `compact_views`, view buffers that the selected rows barely use
    /// are compacted so the array does not pin them; without it the array
    /// keeps the buffers a dense [`Self::read_ir`] of the same rows would.
    pub(crate) fn read_selected_ir(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        self.guard(|inner, data_type| inner.read_selected(sel, data_type, compact_views))
    }

    /// Evaluates `pred` on the active rows of `sel` directly over `PLAIN`
    /// byte-array pages and consumes the evaluated prefix, checking strings for
    /// UTF-8 as a read would; a null row passes with `null_allowed`. Returns
    /// `None`, having read no row, for a column of another type or a next page
    /// of another encoding; otherwise returns the full-window mask of the rows
    /// evaluated and, with [`PlainEvalMode::Select`] (views only), the view
    /// column of the rows that pass.
    pub(crate) fn eval_plain_bytes_ir(
        &mut self,
        sel: &WindowSelection,
        pred: &crate::filter::compile::BytesPred,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        let Some(utf8) = self.plain_bytes else {
            return Ok(None);
        };
        self.guard(|inner, _| inner.eval_plain_bytes(sel, pred, null_allowed, utf8, mode))
    }

    /// Evaluates a primitive `pred` on the active rows of `sel` directly over
    /// `PLAIN` fixed-width pages without constructing full-window value arrays
    /// for rejected rows; with [`PlainEvalMode::Select`], fuses SIMD evaluation
    /// with compress-store compaction into the returned column. Returns `None`,
    /// having read no row, when the column type, predicate, or next page is not
    /// eligible.
    pub(crate) fn eval_plain_fixed_ir(
        &mut self,
        sel: &WindowSelection,
        pred: &crate::filter::compile::TypedPredicate,
        null_allowed: bool,
        mode: PlainEvalMode,
    ) -> Result<Option<(Bitmap, Option<IrColumn>)>> {
        let Some(kind) = self.plain_fixed else {
            return Ok(None);
        };
        self.guard(|inner, _| inner.eval_plain_fixed(sel, kind, pred, null_allowed, mode))
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer than `n` only at the end of the chunk.
    #[cfg(test)]
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner, _| inner.skip(n))
    }

    /// Skips up to `n` rows while keeping any partially skipped unopened page
    /// deferred so selective reads and predicate scans can promote it straight
    /// to tiled streaming decompression without eager whole-page loading.
    pub(crate) fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner, _| inner.skip_deferred(n))
    }

    /// Evaluates `IsNull` (`keep_nulls = true`) or `IsNotNull` (`keep_nulls = false`)
    /// on the next `n` rows without decoding values.
    pub(crate) fn eval_nulls_ir(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        self.guard(|inner, _| inner.eval_nulls(n, keep_nulls))
    }

    /// Attempts dictionary-level predicate evaluation on the next dictionary-encoded
    /// rows of `sel`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal decoder entry point forwarding optional raw byte-predicate fast path"
    )]
    pub(crate) fn eval_dict_filter_ir(
        &mut self,
        sel: &WindowSelection,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        dict_budget_bytes: usize,
        bytes_pred: Option<&crate::filter::compile::BytesPred>,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<IrDictFilterOutcome> {
        let raw_bytes = bytes_pred.zip(self.raw_dict_bytes);
        self.guard(|inner, _| {
            inner.eval_dict_filter(
                sel,
                mode,
                key,
                null_matches,
                dict_budget_bytes,
                raw_bytes,
                eval,
            )
        })
    }

    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    pub(crate) fn page_address(&self) -> Option<usize> {
        self.inner.page_address()
    }

    /// The rows not read or skipped yet, per the footer.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.rows_left()
    }

    /// The type of the arrays read.
    pub(crate) fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.inner.take_page_metrics()
    }

    /// Appends additional sparse data pages to an open sparse reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.inner.push_sparse_pages(pages);
    }

    /// Records pages omitted before reaching this reader.
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.inner.record_pages_skipped(count);
    }
}

/// The pages of the chunk `data`.
fn pages(data: ::bytes::Bytes, chunk: &ChunkMeta, options: &ChunkOptions) -> Result<Pages> {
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
        pages = pages.with_page_pool(std::sync::Arc::clone(pool));
    }
    if let Some((cache, leaf)) = &options.shared_pages {
        pages = pages.with_shared_pages(std::sync::Arc::clone(cache), *leaf);
    }
    if let Some(oi) = &options.offset_index {
        pages = pages.with_offset_index(oi.clone());
    }
    Ok(pages)
}

/// The reader of a leaf column chunk of a nested field, held in memory: its
/// levels and the array of its slots, for the assembly of the field.
///
/// Reads are batches of rows ([`Self::read`]), mixed freely with skips
/// ([`Self::skip`]); a row may span pages. Before a read, a plan
/// ([`Self::extend`]) decodes the levels of the rows to come into a buffer
/// the reads then take them from, and tells their estimated bytes
/// ([`Self::bytes`]), without decoding a value. The values are decoded as by
/// [`FlatLeafDecoder`], with its conversions, for the slots of the leaf
/// only (see [`LeafShape`]): the levels of null and empty lists above it
/// have none. Read as an Arrow dictionary, a batch holds its rows across a
/// change from dictionary-encoded pages to others: it then makes a
/// dictionary of the values of all its slots.
///
/// # Untrusted input
///
/// As [`FlatLeafDecoder`], and: a level past the maximum, a first level
/// that starts no row, a level that does not fit the lists above
/// (`par1_kernel::levels::nested::check_nesting`), fewer or more rows than
/// [`ChunkMeta::num_rows`], and a read whose values overflow the array of
/// the leaf (2 GiB of `Utf8` values) are errors. A read holds the rows it
/// is asked for: the caller bounds them by a plan first. A skip allocates
/// nothing that grows with the rows or levels it passes. After an error the
/// reader is spent.
pub(crate) struct NestedLeafDecoder {
    inner: Box<dyn NestedLeafDecode>,
    spent: bool,
}

impl std::fmt::Debug for NestedLeafDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NestedLeafDecoder")
            .field("rows_left", &self.inner.rows_left())
            .finish_non_exhaustive()
    }
}

impl NestedLeafDecoder {
    /// The reader of the chunk whose bytes are `data` of the leaf `column`,
    /// of the levels `shape`, into arrays of `data_type`.
    ///
    /// # Errors
    ///
    /// As [`FlatLeafDecoder::try_new`], but for a column with repetition
    /// or a definition level above 1; [`ParquetError::General`] for a
    /// `shape` whose levels are not those of `column`.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        let levels = (column.max_def_level(), column.max_rep_level());
        let list_defs_ascend = shape.list_defs.windows(2).all(|w| w[0] < w[1]);
        if levels != (i16::from(shape.max_def), shape.list_defs.len() as i16)
            || !list_defs_ascend
            || shape.slot_def() > shape.max_def
            || !shape.costs_fit()
        {
            return Err(ParquetError::General(format!(
                "column {} has the levels {levels:?}, not those of its field",
                column.path().parts().join(".")
            )));
        }
        let pages = pages(data, chunk, options)?;
        let values = build_decoder(column, data_type, options.utf8, None, false, None)?
            .unwrap_or_else(|| Box::new(NullValues));
        Ok(Self {
            inner: Box::new(NestedLeaf::new(pages, chunk.num_rows, shape, values)),
            spent: false,
        })
    }

    /// Creates a nested leaf reader backed by [`Pages::try_new_sparse`].
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: std::collections::VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        let levels = (column.max_def_level(), column.max_rep_level());
        let list_defs_ascend = shape.list_defs.windows(2).all(|w| w[0] < w[1]);
        if levels != (i16::from(shape.max_def), shape.list_defs.len() as i16)
            || !list_defs_ascend
            || shape.slot_def() > shape.max_def
            || !shape.costs_fit()
        {
            return Err(ParquetError::General(format!(
                "column {} has the levels {levels:?}, not those of its field",
                column.path().parts().join(".")
            )));
        }
        let mut pages = Pages::try_new_sparse(
            dict_prefix,
            sparse_pages,
            chunk.codec,
            options.max_page_size,
            options.verify_checksums,
        )?
        .with_v2_always_compressed(options.v2_always_compressed);
        if let Some(pool) = &options.page_pool {
            pages = pages.with_page_pool(std::sync::Arc::clone(pool));
        }
        if let Some((cache, leaf)) = &options.shared_pages {
            pages = pages.with_shared_pages(std::sync::Arc::clone(cache), *leaf);
        }
        let values = build_decoder(column, data_type, options.utf8, None, false, None)?
            .unwrap_or_else(|| Box::new(NullValues));
        Ok(Self {
            inner: Box::new(NestedLeaf::new(pages, chunk.num_rows, shape, values)),
            spent: false,
        })
    }

    /// Runs `f` on the inner reader, unless the reader is spent.
    fn guard<T>(&mut self, f: impl FnOnce(&mut dyn NestedLeafDecode) -> Result<T>) -> Result<T> {
        if self.spent {
            return Err(ParquetError::General(
                "leaf column reader used after an error".to_string(),
            ));
        }
        self.spent = true;
        let r = f(self.inner.as_mut())?;
        self.spent = false;
        Ok(r)
    }

    /// Decodes the levels of the next rows, at most `rows`, ahead: `true`
    /// once they are whole (or the chunk ends), `false` once the bytes held
    /// ahead pass `limit`. Decodes levels only.
    #[cfg(test)]
    pub(crate) fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        self.guard(|inner| inner.extend(rows, limit))
    }

    /// Same as [`Self::extend`] without compacting the lookahead buffer first.
    pub(crate) fn extend_uncompacted(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        self.guard(|inner| inner.extend_uncompacted(rows, limit))
    }

    /// Prepares the leaf for a selective read spanning `window_rows` rows with
    /// `selected_rows` active rows.
    pub(crate) fn begin_selected(
        &mut self,
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) {
        self.inner
            .begin_selected(compact_views, selected_rows, window_rows);
    }

    /// Extends lookahead levels during a selective read, starting with smaller
    /// level blocks when `sparse` is set.
    pub(crate) fn extend_selected(
        &mut self,
        rows: usize,
        limit: Limit,
        sparse: bool,
    ) -> Result<bool> {
        self.guard(|inner| inner.extend_selected(rows, limit, sparse))
    }

    /// Commits the next `rows` surviving rows into the current selective batch.
    pub(crate) fn take_selected(&mut self, rows: usize) -> Result<usize> {
        self.guard(|inner| inner.take_selected(rows))
    }

    /// Processes `mask` in a batched leaf-local pass, skipping unselected rows
    /// and appending surviving rows into the current selective batch while
    /// enforcing `max_row_bytes` on every surviving row.
    pub(crate) fn take_selected_mask(
        &mut self,
        mask: crate::selection::MaskSlice<'_>,
        max_row_bytes: u64,
    ) -> Result<usize> {
        self.guard(|inner| inner.take_selected_mask(mask, max_row_bytes))
    }

    /// Estimated retained bytes accumulated in the current selective batch.
    pub(crate) fn selected_bytes(&self) -> u64 {
        self.inner.selected_bytes()
    }

    /// Finalizes the current selective batch into `out`.
    pub(crate) fn finish_selected(&mut self, out: &mut LeafBatch) -> Result<()> {
        self.guard(|inner| inner.finish_selected(out))
    }

    /// Compacts consumed levels and row ends out of the lookahead buffer.
    pub(crate) fn compact_ahead(&mut self) {
        self.inner.compact_ahead();
    }

    /// Whether this leaf has repetition levels (`max_rep > 0`).
    pub(crate) fn is_repeated(&self) -> bool {
        self.inner.is_repeated()
    }

    /// Whether this leaf is backed by sparse `OffsetIndex`-selected pages.
    pub(crate) fn is_sparse(&self) -> bool {
        self.inner.is_sparse()
    }

    /// The rows whose levels are whole ahead.
    pub(crate) fn ready(&self) -> usize {
        self.inner.ready()
    }

    /// The estimated bytes held ahead, with the value bytes if `values`.
    pub(crate) fn held(&self, values: bool) -> u64 {
        self.inner.held(values)
    }

    /// The levels in the buffer of levels ahead, and the room it holds,
    /// for tests.
    #[cfg(test)]
    pub(crate) fn ahead_buffer(&self) -> (usize, usize) {
        self.inner.ahead_buffer()
    }

    /// The estimated bytes of the next row, whole or not, without the
    /// value bytes and the rows after it.
    pub(crate) fn first_row(&self) -> u64 {
        self.inner.first_row()
    }

    /// The estimated bytes of the next `rows` rows, at most those ready.
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        self.inner.bytes(rows)
    }

    /// The levels of the last read.
    pub(crate) fn levels(&self) -> LeafLevels<'_> {
        self.inner.levels()
    }

    /// The levels decoded so far.
    #[cfg(test)]
    pub(crate) fn decoded(&self) -> u64 {
        self.inner.decoded()
    }

    /// Reads the next rows, at most `n`, into `out`: fewer at the end of
    /// the chunk.
    pub(crate) fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        self.guard(|inner| inner.read(n, out))
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer only at the end of the chunk.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner| inner.skip(n))
    }

    /// The rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.rows_left()
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.inner.take_page_metrics()
    }

    /// Appends additional sparse data pages to an open sparse reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.inner.push_sparse_pages(pages);
    }

    /// Records pages omitted before reaching this reader.
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.inner.record_pages_skipped(count);
    }
}

/// Whether `column` read as `target` with `utf8` holds plain byte arrays
/// whose `PLAIN` pages [`FlatLeafDecoder::eval_plain_bytes_ir`] can walk, and
/// if so whether their values are checked for UTF-8. Replaced strings are
/// left out: the decoder is the one to tell what a replaced value becomes.
fn plain_bytes(column: &ColumnDescriptor, target: &DataType, utf8: Utf8Mode) -> Option<bool> {
    if column.physical_type() != PhysicalType::BYTE_ARRAY {
        return None;
    }
    match target {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            (utf8 == Utf8Mode::Strict).then_some(true)
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => Some(false),
        _ => None,
    }
}

/// Whether `column` read as `target` with `utf8` can evaluate [`BytesPred`]
/// directly over raw `PLAIN` `BYTE_ARRAY` dictionary pages without
/// materializing a dictionary `IrColumn`.
fn raw_dict_bytes(
    column: &ColumnDescriptor,
    target: &DataType,
    utf8: Utf8Mode,
) -> Option<RawDictBytesMode> {
    if column.physical_type() != PhysicalType::BYTE_ARRAY {
        return None;
    }
    let value_type = match target {
        DataType::Dictionary(_, value) => value.as_ref(),
        other => other,
    };
    match value_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(match utf8 {
            Utf8Mode::Strict => RawDictBytesMode::Utf8Strict,
            Utf8Mode::Replace => RawDictBytesMode::Utf8Replace,
        }),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            Some(RawDictBytesMode::Binary)
        }
        _ => None,
    }
}

/// Builds the boxed [`DynValueDecoder`] for leaf `column` into `target`, with
/// strings checked as `utf8` says. Returns `Ok(None)` for [`DataType::Null`].
fn build_decoder(
    column: &ColumnDescriptor,
    target: &DataType,
    utf8: Utf8Mode,
    max_batch_bytes: Option<usize>,
    short_reads: bool,
    page_pool: Option<std::sync::Arc<PagePool>>,
) -> Result<Option<Box<dyn DynValueDecoder>>> {
    use DataType as D;
    use PhysicalType as P;

    macro_rules! fixed {
        ($kind:expr, $layout:ident) => {
            Ok(Some(Box::new(Fixed::new($kind, ColumnData::$layout))))
        };
    }

    let physical = column.physical_type();
    // The column and the target, for the errors of checked conversions
    let what = || -> std::sync::Arc<str> {
        format!("column {} as {target}", column.path().parts().join(".")).into()
    };
    let width = || match column.type_length() {
        Some(w) if w > 0 => Ok(w as usize),
        w => Err(ParquetError::General(format!(
            "FIXED_LEN_BYTE_ARRAY column of length {w:?}"
        ))),
    };

    // No writer writes a decimal of more bytes, and a reader that took one
    // would convert values of any length
    let decimal_width = || match width()? {
        w if w > MAX_DECIMAL_LEN => Err(ParquetError::General(format!(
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
                return Err(ParquetError::General(format!(
                    "cannot read {what}: {key} is not a dictionary key type"
                )));
            };
            if matches!(value.as_ref(), D::Dictionary(..)) {
                return Err(ParquetError::General(format!(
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
        (P::INT32, D::UInt32) => fixed!(Native::<u32>::new(), UInt32),
        (P::INT32, D::Int8) => fixed!(NarrowI32::<i8>::new(), Int8),
        (P::INT32, D::Int16) => fixed!(NarrowI32::<i16>::new(), Int16),
        (P::INT32, D::UInt8) => fixed!(NarrowI32::<u8>::new(), UInt8),
        (P::INT32, D::UInt16) => fixed!(NarrowI32::<u16>::new(), UInt16),
        (P::INT32, D::Int64 | D::Timestamp(..) | D::Decimal64(..)) => {
            fixed!(Cast::new(|v: i32| i64::from(v)), Int64)
        }
        (P::INT32, D::Date64) => fixed!(Cast::new(|v: i32| i64::from(v) * 86_400_000), Int64),
        (P::INT32, D::Decimal128(..)) => fixed!(Cast::new(|v: i32| i128::from(v)), Decimal128),
        (P::INT32, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i32| Int256::from_i128(v.into())), Decimal256)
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
        (P::INT64, D::UInt64) => fixed!(Native::<u64>::new(), UInt64),
        (P::INT64, D::Decimal32(..)) => fixed!(NarrowI64::new(what()), Int32),
        (P::INT64, D::Decimal128(..)) => fixed!(Cast::new(|v: i64| i128::from(v)), Decimal128),
        (P::INT64, D::Decimal256(..)) => {
            fixed!(Cast::new(|v: i64| Int256::from_i128(v.into())), Decimal256)
        }

        (P::INT96, D::Timestamp(unit, _)) => fixed!(Int96(int96_unit(*unit)), Int64),

        (P::FLOAT, D::Float32) => fixed!(Native::<f32>::new(), Float32),
        (P::DOUBLE, D::Float64) => fixed!(Native::<f64>::new(), Float64),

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
            fixed!(ByteDecimal::<i128>::new(what()), Decimal128)
        }
        (P::BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(ByteDecimal::<Int256>::new(what()), Decimal256)
        }

        (P::FIXED_LEN_BYTE_ARRAY, D::FixedSizeBinary(w))
            if usize::try_from(*w).ok() == width().ok() =>
        {
            Ok(Some(Box::new(match max_batch_bytes {
                Some(limit) => FixedBinary::with_max_bytes(width()?, limit),
                None => FixedBinary::new(width()?),
            })))
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Float16) if width()? == 2 => {
            fixed!(Native::<u16>::new(), Float16)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal32(_, _)) => {
            fixed!(FlbaDecimal::<i32>::new(decimal_width()?, what()), Int32)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal64(_, _)) => {
            fixed!(FlbaDecimal::<i64>::new(decimal_width()?, what()), Int64)
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal128(_, _)) => {
            fixed!(
                FlbaDecimal::<i128>::new(decimal_width()?, what()),
                Decimal128
            )
        }
        (P::FIXED_LEN_BYTE_ARRAY, D::Decimal256(_, _)) => {
            fixed!(
                FlbaDecimal::<Int256>::new(decimal_width()?, what()),
                Decimal256
            )
        }
        // Months, days and milliseconds, little-endian, as arrow-rs reads
        // them (as `i32`); `YearMonth` and `DayTime` fail on a value whose
        // other parts are not zero
        (P::FIXED_LEN_BYTE_ARRAY, D::Interval(unit)) if width()? == 12 => match unit {
            IntervalUnit::YearMonth => fixed!(NarrowInterval::<YearMonth>::new(what()), YearMonth),
            IntervalUnit::DayTime => {
                fixed!(NarrowInterval::<DayTime>::new(what()), DayTime)
            }
            IntervalUnit::MonthDayNano => fixed!(
                FixedMap::<12, _>(|b: [u8; 12]| {
                    let (months, days, millis) = interval_parts(b);
                    MonthDayNano {
                        months,
                        days,
                        nanoseconds: i64::from(millis) * 1_000_000,
                    }
                }),
                MonthDayNano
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
