//! The interface between [`ColumnEncoder`](super::ColumnEncoder) and the
//! value encoder of each kind of physical type.
//!
//! The column encoder calls a value encoder once per step (a run of rows
//! that fits the open page and the next dictionary check) and once per page,
//! never per value, so a trait object costs nothing measurable here.

use arrow_array::Array;
use arrow_schema::{DataType, Field};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, ColumnPath};
use par1_format::statistics::Statistics;
use par1_format::types::{Encoding, Type as PhysicalType};

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::boolean::BoolEncoder;
use super::byte::ByteArrayEncoder;
use super::byte::input::ByteKind;
use super::flba::FlbaEncoder;
use super::primitive;
use crate::properties::WriterProperties;
use crate::stats::IndexOrder;
use par1_arrow::dict_input::keyed_values;

/// What a value encoder did with the rows it was offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Took this many rows (at least one) into the page.
    Took(usize),
    /// The next value does not fit the page: close it, then step again.
    FlushPage,
    /// The dictionary is due for a check before the next value.
    Check,
}

/// What to do with the dictionary after [`ValueEncoder::check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Decision {
    Keep,
    /// Close the open page and write the rest of the chunk in the fallback
    /// encoding.
    Fallback,
    /// No page was written yet: drop the dictionary and the open page, and
    /// write the chunk in the fallback encoding from its first row.
    Restart,
}

/// Statistics of one page's values.
pub(crate) struct PageStats {
    /// Min and max as the column index stores them, truncated for byte arrays.
    pub(crate) min: Vec<u8>,
    pub(crate) max: Vec<u8>,
    /// `Some` for floating point columns.
    pub(crate) nan_count: Option<u64>,
    /// For the page header.
    pub(crate) header: Option<Statistics>,
}

/// One encoded page of values.
pub(crate) struct ValuesPage {
    pub(crate) encoding: Encoding,
    /// `None` without statistics, for a page of only nulls, and for values
    /// without min / max such as intervals.
    pub(crate) stats: Option<PageStats>,
    /// The byte array value lengths, for byte array columns.
    pub(crate) unencoded_bytes: Option<i64>,
}

/// The values of one leaf column: page sizing, dictionary decisions, value
/// encoding and statistics.
pub(crate) trait ValueEncoder: Send + std::fmt::Debug {
    /// Returns an error unless `array` is valid input for this encoder.
    fn check_array(&mut self, array: &dyn Array) -> Result<()>;

    /// The most rows of the next page.
    fn page_rows(&self) -> usize;

    /// Takes the longest prefix of the rows `offset..offset + rows` of
    /// `array` that fits the page and, with a dictionary, the next check.
    ///
    /// With `force`, takes all of them, past any limit: the rest of a row of
    /// a nested column, as pages end only between rows.
    fn step(&mut self, array: &dyn Array, offset: usize, rows: usize, force: bool) -> Result<Step>;

    /// Bits of each PLAIN-encoded value for fixed-width values written
    /// PLAIN, else 0, for estimating the size of pages of nested columns.
    fn plain_value_bits(&self) -> u64 {
        0
    }

    /// Whether [`Self::check`] is due after a step that took rows.
    fn check_due(&self) -> bool {
        false
    }

    /// Decides whether to keep the dictionary.
    fn check(&mut self) -> Decision {
        Decision::Keep
    }

    /// Writes the rest of the chunk in the fallback encoding. The open page
    /// is empty.
    fn switch_to_fallback(&mut self) {}

    /// Drops the dictionary and the open page, before any page was written,
    /// so that the chunk can be written in the fallback encoding from the
    /// start.
    fn discard_dictionary(&mut self) {}

    /// Upper bound of the encoded values of the open page, which holds
    /// `values` values, for estimating the chunk size.
    fn estimated_page_bytes(&self, values: usize) -> usize;

    /// Upper bound of the bytes [`Self::encode_page`] writes for the open
    /// page, which holds `values` values.
    fn encoded_page_bound(&self, values: usize) -> usize {
        self.estimated_page_bytes(values)
    }

    /// Bytes of the dictionary page so far.
    fn estimated_dictionary_bytes(&self) -> usize {
        0
    }

    /// The length of the values of page header statistics, or `None`
    /// without page header statistics.
    fn header_value_len(&self) -> Option<usize>;

    /// Encodes the open page's values, from `segments`, to `out`, and
    /// computes its statistics.
    fn encode_page(
        &mut self,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage>;

    /// Returns the encoded values of `segments` borrowed directly from the
    /// input array without copying, if the page is a single non-null segment
    /// whose bytes are already PLAIN-encoded, updating statistics and hashes.
    fn borrow_page<'a>(
        &mut self,
        _segments: &'a [Segment],
        _null_count: usize,
    ) -> Result<Option<(&'a [u8], ValuesPage)>> {
        Ok(None)
    }

    /// The PLAIN-encoded dictionary page and its number of values, if the
    /// chunk has dictionary-encoded pages.
    fn dictionary_page(&self) -> Option<(&[u8], usize)> {
        None
    }

    /// The order of [`PageStats::min`] and [`PageStats::max`].
    fn index_order(&self) -> IndexOrder;

    /// Whether the column holds floating point values, whose statistics
    /// count NaN.
    fn is_float(&self) -> bool {
        false
    }

    /// Returns the chunk statistics, with the distinct count `distinct`, and
    /// resets them for the next chunk.
    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics;

    /// Resets the chunk state for the next chunk, keeping the buffers.
    fn reset(&mut self);

    /// Gives the column the value hashes of its bloom filters or distinct
    /// counts, before the first value.
    fn set_hashes(&mut self, hashes: Box<ChunkHashes>);

    /// The column's value hashes, if it keeps them.
    fn hashes(&self) -> Option<&ChunkHashes>;

    /// The chunk's bloom filter, if `bloom` and the column has one, and
    /// distinct count, if it counts them, of every value of the chunk. The
    /// pages must have been encoded.
    fn take_summary(&mut self, bloom: bool) -> Result<ChunkSummary>;
}

/// The value encoder of `field` stored in the leaf column `descr`.
///
/// Returns [`ParquetError::NYI`] for combinations this writer cannot encode.
pub(crate) fn value_encoder(
    field: &Field,
    descr: &ColumnDescriptor,
    props: &WriterProperties,
) -> Result<Box<dyn ValueEncoder>> {
    let data_type = field.data_type();
    let nyi = || {
        ParquetError::NYI(format!(
            "par1 cannot write {data_type} as {} yet",
            descr.physical_type()
        ))
    };

    let (values, _) = keyed_values(data_type);
    let mut encoder: Box<dyn ValueEncoder> = match (ByteKind::of(values), descr.physical_type()) {
        (Some(_), PhysicalType::BYTE_ARRAY) => Box::new(ByteArrayEncoder::try_new(descr, props)?),
        (Some(_), _) => return Err(nyi()),
        (None, PhysicalType::BOOLEAN) if *values == DataType::Boolean => {
            Box::new(BoolEncoder::try_new(descr, props)?)
        }
        (None, PhysicalType::FIXED_LEN_BYTE_ARRAY) => {
            Box::new(FlbaEncoder::try_new(data_type, descr, props).ok_or_else(nyi)?)
        }
        (None, _) => primitive::try_new(data_type, descr, props).ok_or_else(nyi)?,
    };

    if let Some(hashes) = ChunkHashes::try_new(props, descr.path())? {
        encoder.set_hashes(hashes);
    }

    Ok(encoder)
}

/// Downcasts `array`, or returns the error for a column that expects
/// `expected` values.
pub(crate) fn downcast<T: 'static>(
    array: &dyn Array,
    expected: impl std::fmt::Display,
) -> Result<&T> {
    array.as_any().downcast_ref::<T>().ok_or_else(|| {
        ParquetError::InvalidInput(format!(
            "Incompatible type: column expects {expected} values, got {}",
            array.data_type()
        ))
    })
}

/// The data page row count limit of the column at `path`.
pub(crate) fn page_row_limit(props: &WriterProperties, path: &ColumnPath) -> usize {
    props
        .column_data_page_row_count_limit(path)
        .clamp(1, i32::MAX as usize)
}

/// The most rows of a page of PLAIN values of `value_bits` bits each, from
/// the page size and row count limits of the column at `path`.
pub(crate) fn plain_page_rows(
    props: &WriterProperties,
    path: &ColumnPath,
    value_bits: usize,
) -> usize {
    (props.column_data_page_size_limit(path).saturating_mul(8) / value_bits)
        .min(page_row_limit(props, path))
        .max(1)
}
