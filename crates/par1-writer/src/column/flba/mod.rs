//! `FIXED_LEN_BYTE_ARRAY` columns: dictionary encoding with
//! [`FlbaDictionary`], falling back to PLAIN, `BYTE_STREAM_SPLIT` or
//! `DELTA_BYTE_ARRAY`.
//!
//! PLAIN pages are encoded straight from the Arrow values into the page
//! buffer and their statistics computed from the encoded bytes. Dictionary
//! and `DELTA_BYTE_ARRAY` steps gather the PLAIN values of up to a check
//! interval of rows (the Arrow values themselves for fixed-size binary and
//! `Float16` without nulls, and 16-byte decimals without nulls are interned
//! as their `i128`s); `DELTA_BYTE_ARRAY` steps compute the page statistics
//! from the same bytes, and so do `BYTE_STREAM_SPLIT` pages for each segment.
//! Dictionary-encoded pages take their min and max from the distinct values
//! they refer to, except for `Float16`, whose NaNs are counted per row.

pub(crate) mod dict;
mod input;
mod stats;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::Statistics;
use par1_format::types::{Encoding, LogicalType};
use par1_ir::schema::IrType;

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::byte::stats::{ByteMinMax, Order, truncate_max, truncate_min, truncated_statistics};
use super::dict_input::{Cached, KeyedLeafView, Remap, keyed_state, keyed_values};
use super::dictionary::{AbandonPolicy, Dictionary};
use super::encoding::{PageCut, delta_layout, fallback_encoding};
use super::input::{Borrowed, validity};
use super::values::{
    Decision, PageStats, Step, ValueEncoder, ValuesPage, page_row_limit, plain_page_rows,
    valid_values,
};
use crate::column::mask_window;
use crate::leaf::LeafColumnData;
use crate::options::{StatisticsLevel, WriteOptions};
use crate::stats::{IndexOrder, bytes_greater};
use dict::{FlbaDictionary, max_probe_len};
use input::{FlbaInput, fsb_width};
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::DeltaByteArrayEncoder;
use par1_kernel::validity::{prefix_with_values, valid_runs};
use stats::{MinMaxFn, is_decimal};

/// The encoding of the pages that do not use the dictionary.
#[derive(Debug)]
enum Fallback {
    Plain,
    Split(ByteStreamSplitEncoder),
    /// Encoded as the rows are taken, the prefix lengths to `staged`.
    Delta {
        encoder: Box<DeltaByteArrayEncoder>,
        staged: Vec<u8>,
        cut: PageCut,
    },
}

impl Fallback {
    fn try_new(descr: &ColumnDescriptor, props: &WriteOptions, width: usize) -> Option<Self> {
        Some(match fallback_encoding(descr, props) {
            Encoding::PLAIN => Self::Plain,
            Encoding::BYTE_STREAM_SPLIT => {
                Self::Split(ByteStreamSplitEncoder::try_new(width).ok()?)
            }
            Encoding::DELTA_BYTE_ARRAY => {
                let mut encoder = DeltaByteArrayEncoder::new(delta_layout::<i32>(descr, props));
                encoder.begin_open();
                Self::Delta {
                    encoder: Box::new(encoder),
                    staged: Vec::new(),
                    cut: PageCut::new(props.column_data_page_bytes(descr.path())),
                }
            }
            _ => return None,
        })
    }

    fn encoding(&self) -> Encoding {
        match self {
            Self::Plain => Encoding::PLAIN,
            Self::Split(_) => Encoding::BYTE_STREAM_SPLIT,
            Self::Delta { .. } => Encoding::DELTA_BYTE_ARRAY,
        }
    }

    fn clear(&mut self) {
        if let Self::Delta {
            encoder,
            staged,
            cut,
        } = self
        {
            encoder.begin_open();
            staged.clear();
            cut.reset();
        }
    }
}

/// The entries of the Arrow dictionary of `DictionaryArray` input, as PLAIN
/// values, and their Parquet dictionary keys.
#[derive(Debug, Default)]
struct Keyed {
    entries: Cached,
    physical: Vec<u8>,
    remap: Remap,
    /// PLAIN values of the entries being interned.
    pending: Vec<u8>,
}

impl Keyed {
    /// Encodes the entries of the dictionary of `array`, unless they are
    /// those of the last one.
    fn load(&mut self, array: KeyedLeafView<'_>, input: FlbaInput) -> Result<()> {
        let values = array.values;

        if self.entries.is_of(values) {
            return Ok(());
        }

        self.physical.clear();
        let result = input.append(values, 0, values.len(), values.len(), &mut self.physical);

        if result.is_err() {
            self.entries.clear();
        }

        result
    }

    /// Appends the PLAIN values of the valid rows `offset..offset + len` of
    /// `array` to `out`.
    fn gather(
        &self,
        array: KeyedLeafView<'_>,
        offset: usize,
        len: usize,
        width: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let keys = &array.keys[offset..offset + len];
        let entries = self.physical.as_slice();

        for (s, e) in valid_runs(mask_window(array.nulls, offset, len)?, len) {
            for &k in &keys[s..e] {
                let at = k as usize * width;
                out.extend_from_slice(&entries[at..at + width]);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct Config {
    width: usize,
    /// Rows per page in the fallback encoding, from the row count limit and,
    /// for encodings of known size, the byte limit.
    fallback_rows: usize,
    statistics: StatisticsLevel,
    header_statistics: bool,
    /// `Some` if min and max are truncated, to these lengths for chunk and
    /// page header statistics and for the column index.
    truncation: Option<(Option<usize>, Option<usize>)>,
}

/// Encoder of the values of a `FIXED_LEN_BYTE_ARRAY` column.
pub(crate) struct FlbaEncoder {
    input: FlbaInput,
    /// With the order of the values; `None` without min / max statistics.
    min_max: Option<(MinMaxFn, Order)>,
    fixed_size_binary: bool,
    config: Config,
    dict: Dictionary<FlbaDictionary>,
    fallback: Fallback,
    /// For `DictionaryArray` input, made on its first array.
    keyed: Option<Box<Keyed>>,
    /// Gathered PLAIN values of one step, or of one segment of a
    /// `BYTE_STREAM_SPLIT` page.
    scratch: Vec<u8>,
    page: ByteMinMax,
    page_nans: u64,
    /// Whether the min and max of the open dictionary-encoded page's keys
    /// are still to be merged into [`Self::page`], as for a type without NaNs.
    page_keyed: bool,
    /// Which keys the open page refers to, while finding their min and max.
    seen: Vec<bool>,
    chunk: ByteMinMax,
    chunk_nans: Option<u64>,
    hashes: Option<Box<ChunkHashes>>,
}

impl std::fmt::Debug for FlbaEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlbaEncoder")
            .field("config", &self.config)
            .field("dict", &self.dict)
            .finish_non_exhaustive()
    }
}

impl FlbaEncoder {
    /// Returns the encoder for `data_type` stored in the column `descr`, or
    /// `None` if this writer cannot encode that combination.
    pub(crate) fn try_new(
        data_type: &IrType,
        descr: &ColumnDescriptor,
        props: &WriteOptions,
    ) -> Option<Self> {
        let width = descr
            .type_length()
            .and_then(|l| usize::try_from(l).ok())
            .filter(|&w| w > 0)?;
        let (data_type, _) = keyed_values(data_type);
        let input = FlbaInput::of(data_type, width)?;
        let order = Order::of(descr);

        if order == Some(Order::Float16) && width != 2 {
            return None;
        }

        let path = descr.path();
        let statistics = props.column_statistics(path);
        let truncate = !is_decimal(descr) && descr.logical_type() != Some(&LogicalType::Float16);
        let fallback = Fallback::try_new(descr, props, width)?;
        let config = Config {
            width,
            fallback_rows: match fallback {
                Fallback::Delta { .. } => page_row_limit(props, path),
                _ => plain_page_rows(props, path, 8 * width),
            },
            statistics,
            header_statistics: statistics == StatisticsLevel::Page
                && props.column_page_header_statistics(path)
                && order.is_some(),
            truncation: truncate.then(|| {
                (
                    props.statistics_truncate_length(),
                    props.column_index_truncate_length(),
                )
            }),
        };

        let dict = FlbaDictionary::new(width);
        let policy = AbandonPolicy::of(descr, props);

        Some(Self {
            input,
            min_max: order.map(|o| (o.kernel(width), o)),
            fixed_size_binary: matches!(data_type, IrType::FixedSizeBinary(_) | IrType::Uuid),
            config,
            dict: Dictionary::new(dict, props, path, max_probe_len(width), policy),
            fallback,
            keyed: None,
            scratch: Vec::new(),
            page: ByteMinMax::default(),
            page_nans: 0,
            page_keyed: false,
            seen: Vec::new(),
            chunk: ByteMinMax::default(),
            chunk_nans: None,
            hashes: None,
        })
    }

    /// The PLAIN values of `array[offset..offset + rows]`, of which `values`
    /// are valid: borrowed from the array, or gathered in the scratch buffer.
    #[expect(clippy::too_many_arguments, reason = "the input and the rows")]
    fn plain_values<'a>(
        input: FlbaInput,
        keyed: Option<&mut Keyed>,
        width: usize,
        scratch: &'a mut Vec<u8>,
        array: &'a LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
    ) -> Result<&'a [u8]> {
        if let (Some(keyed), Some(dict)) = (keyed, array.as_keyed()) {
            keyed.load(dict, input)?;
            scratch.clear();
            keyed.gather(dict, offset, rows, width, scratch)?;
            return Ok(scratch.as_slice());
        }

        let flat = array.as_flat()?;
        match input.borrow {
            Some(borrow) if values == rows => Ok(borrow(flat, offset, rows)?.bytes()),
            _ => {
                scratch.clear();
                input.append(flat, offset, rows, values, scratch)?;
                Ok(scratch.as_slice())
            }
        }
    }

    /// A dictionary step of `DictionaryArray` input: maps the keys of the
    /// valid rows `offset..offset + rows` to Parquet keys.
    fn keyed_step(&mut self, array: KeyedLeafView<'_>, offset: usize, rows: usize) -> Result<()> {
        let width = self.config.width;
        let keyed = &mut **self.keyed.get_or_insert_with(Box::default);
        keyed.load(array, self.input)?;

        if let Some((min_max, order)) = self.min_max
            && self.config.statistics != StatisticsLevel::None
        {
            if order == Order::Float16 {
                self.scratch.clear();
                keyed.gather(array, offset, rows, width, &mut self.scratch)?;
                self.page_nans += min_max(&self.scratch, width, &mut self.page);
            } else {
                // The min and max of the page's distinct keys, once it is complete
                self.page_keyed = true;
            }
        }

        let Keyed {
            physical,
            remap,
            pending,
            ..
        } = keyed;
        let dict = &mut self.dict;

        remap.map(array, offset, rows, &mut dict.keys, |entries, out| {
            pending.clear();

            for &k in entries {
                let at = k as usize * width;
                pending.extend_from_slice(&physical[at..at + width]);
            }

            dict.values.intern(pending, out)
        })
    }

    /// Merges the min and max of the values of the open dictionary-encoded
    /// page's keys into the page's, if [`Self::page_keyed`].
    fn merge_key_min_max(&mut self) {
        if !std::mem::take(&mut self.page_keyed) {
            return;
        }

        let Some((min_max, _)) = self.min_max else {
            return;
        };

        let width = self.config.width;
        let keys = self.dict.keys.as_slice();
        let distinct = self.dict.values.len();
        let page = self.dict.values.page_bytes();
        let value = |k: u32| &page[k as usize * width..(k as usize + 1) * width];

        self.scratch.clear();

        let values = if 2 * distinct < keys.len() {
            // One store per value, after which each distinct key is read once
            self.seen.clear();
            self.seen.resize(distinct, false);
            let seen = self.seen.as_mut_slice();

            for &k in keys {
                seen[k as usize] = true;
            }

            if seen.iter().all(|&s| s) {
                page
            } else {
                let mut at = 0;

                for run in seen.chunk_by(|a, b| a == b) {
                    if run[0] {
                        self.scratch
                            .extend_from_slice(&page[at * width..(at + run.len()) * width]);
                    }

                    at += run.len();
                }

                self.scratch.as_slice()
            }
        } else {
            for &k in keys {
                self.scratch.extend_from_slice(value(k));
            }

            self.scratch.as_slice()
        };

        self.page_nans += min_max(values, width, &mut self.page);
    }

    /// Adds `bytes`, PLAIN values, to the min, max and NaN count of the page.
    fn add_page_values(&mut self, bytes: &[u8]) {
        if let Some((min_max, _)) = self.min_max
            && self.config.statistics != StatisticsLevel::None
        {
            self.page_nans += min_max(bytes, self.config.width, &mut self.page);
        }
    }

    /// A step of a `DELTA_BYTE_ARRAY` page: encodes the valid values of the
    /// longest prefix of the rows that fits the next cut.
    fn delta_step(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        let Fallback::Delta { cut, .. } = &self.fallback else {
            unreachable!("not DELTA_BYTE_ARRAY");
        };

        let cap = if force { usize::MAX } else { cut.step_values() };
        let (rows, values) =
            prefix_with_values(mask_window(validity(array), offset, rows)?, rows, cap);

        if rows == 0 {
            return Ok(Step::FlushPage);
        }

        let mut scratch = std::mem::take(&mut self.scratch);
        let width = self.config.width;
        let keyed = keyed_state(&mut self.keyed, array);
        let bytes = Self::plain_values(
            self.input,
            keyed,
            width,
            &mut scratch,
            array,
            offset,
            rows,
            values,
        )?;
        self.add_page_values(bytes);

        if let Some(hashes) = &mut self.hashes {
            hashes.insert_fixed(bytes, width)?;
        }

        if let Fallback::Delta {
            encoder,
            staged,
            cut,
        } = &mut self.fallback
        {
            encoder.put_fixed(staged, bytes, width)?;
            cut.took(values, encoder.estimated_len());
        }

        self.scratch = scratch;

        Ok(Step::Took { rows, values })
    }

    /// Encodes the open page's values in the fallback encoding to `out`.
    fn encode_fallback(&mut self, segments: &[Segment], out: &mut Vec<u8>) -> Result<()> {
        let want_stats = self.config.statistics != StatisticsLevel::None;

        match &mut self.fallback {
            Fallback::Plain => {
                let start = out.len();

                for s in segments {
                    let (array, values) = (s.array.as_ref(), s.len - s.nulls);

                    match array.as_keyed() {
                        None => {
                            self.input
                                .append(array.as_flat()?, s.offset, s.len, values, out)?
                        }
                        Some(dict) => {
                            let keyed = &mut **self.keyed.get_or_insert_with(Box::default);
                            keyed.load(dict, self.input)?;
                            keyed.gather(dict, s.offset, s.len, self.config.width, out)?;
                        }
                    }
                }

                if let Some((min_max, _)) = self.min_max
                    && want_stats
                {
                    self.page_nans = min_max(&out[start..], self.config.width, &mut self.page);
                }

                if let Some(hashes) = &mut self.hashes {
                    hashes.insert_fixed(&out[start..], self.config.width)?;
                }
            }
            Fallback::Split(_) => {
                let values = segments.iter().map(|s| s.len - s.nulls).sum::<usize>();
                let mut scratch = std::mem::take(&mut self.scratch);

                if let Fallback::Split(split) = &mut self.fallback {
                    split.begin(out, values);
                }

                for s in segments {
                    let (array, values) = (s.array.as_ref(), s.len - s.nulls);
                    let bytes = Self::plain_values(
                        self.input,
                        keyed_state(&mut self.keyed, array),
                        self.config.width,
                        &mut scratch,
                        array,
                        s.offset,
                        s.len,
                        values,
                    )?;
                    self.add_page_values(bytes);

                    if let Some(hashes) = &mut self.hashes {
                        hashes.insert_fixed(bytes, self.config.width)?;
                    }

                    if let Fallback::Split(split) = &mut self.fallback {
                        split.put(out, bytes)?;
                    }
                }

                self.scratch = scratch;

                if let Fallback::Split(split) = &mut self.fallback {
                    split.finish()?;
                }
            }
            Fallback::Delta {
                encoder,
                staged,
                cut,
            } => {
                encoder.finish_open(staged, out);
                encoder.begin_open();
                cut.reset();
            }
        }

        Ok(())
    }

    /// Merges the page's min, max and NaN count into the chunk statistics,
    /// and returns the page statistics.
    fn page_stats(&mut self, null_count: u64) -> Option<PageStats> {
        let (_, order) = self.min_max?;
        let (min, max) = self.page.get()?;
        self.chunk.merge(min, max, order);
        let nan_count = (order == Order::Float16).then_some(self.page_nans);

        if let Some(n) = nan_count {
            *self.chunk_nans.get_or_insert(0) += n;
        }

        let (stats_len, index_len) = self.config.truncation.unwrap_or((None, None));
        let header = self.config.header_statistics.then(|| {
            let stats = truncated_statistics(Some((min, max)), null_count, stats_len, false, None);
            stats.with_nan_count(nan_count)
        });

        Some(PageStats {
            min: truncate_min(min, index_len, false).0,
            max: truncate_max(max, index_len, false).0,
            nan_count,
            header,
        })
    }
}

impl ValueEncoder for FlbaEncoder {
    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        let array = match array.as_keyed() {
            None => array.as_flat()?,
            Some(dict) => dict.values,
        };

        self.input.append(array, 0, 0, 0, &mut Vec::new())?;

        if self.fixed_size_binary {
            let width = fsb_width(array)?;

            if width != self.config.width {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Incompatible type: column expects values of {} bytes, got {width}",
                    self.config.width
                )));
            }
        }

        Ok(())
    }

    fn page_rows(&self) -> usize {
        if self.dict.is_fallback() {
            self.config.fallback_rows
        } else {
            self.dict.page_rows()
        }
    }

    fn step(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        if self.dict.is_fallback() {
            return match self.fallback {
                Fallback::Delta { .. } => self.delta_step(array, offset, rows, force),
                _ => Ok(Step::Took {
                    rows,
                    values: valid_values(validity(array), offset, rows),
                }),
            };
        }

        let width = self.config.width;
        let limits = self.dict.limits(rows, force);
        let mut by_bytes = limits.bytes / width;

        if by_bytes == 0 && limits.force_first {
            by_bytes = 1;
        }

        let (rows, values) = prefix_with_values(
            mask_window(validity(array), offset, limits.rows)?,
            limits.rows,
            limits.values.min(by_bytes),
        );

        if rows == 0 {
            return Ok(self.dict.blocked());
        }

        if let Some(dict) = array.as_keyed() {
            self.keyed_step(dict, offset, rows)?;
            self.dict.took(rows, values, values * width);
            return Ok(Step::Took { rows, values });
        }

        let flat = array.as_flat()?;

        let has_nulls = values < rows;
        let mut per_row = None;

        if let Some((min_max, order)) = self.min_max
            && self.config.statistics != StatisticsLevel::None
        {
            // NaNs are counted per row. Otherwise, while a full page would
            // likely refer to few distinct values, the min and max of the
            // page's distinct keys, once it is complete
            if order != Order::Float16 && 2 * self.dict.values.len() < self.dict.page_value_cap() {
                self.page_keyed = true;
            } else {
                per_row = Some(min_max);
            }
        }

        match self.input.native {
            Some(native) if !has_nulls && per_row.is_none() => {
                let native = native(flat, offset, rows)?;
                self.dict.values.intern_i128(native, &mut self.dict.keys)?;
            }
            _ => {
                let bytes = match self.input.borrow {
                    Some(borrow) if !has_nulls => borrow(flat, offset, rows)?.bytes(),
                    _ => {
                        self.scratch.clear();
                        self.input
                            .append(flat, offset, rows, values, &mut self.scratch)?;
                        self.scratch.as_slice()
                    }
                };

                debug_assert_eq!(bytes.len(), values * width);

                if let Some(min_max) = per_row {
                    self.page_nans += min_max(bytes, width, &mut self.page);
                }

                self.dict.values.intern(bytes, &mut self.dict.keys)?;
            }
        }

        self.dict.took(rows, values, values * width);

        Ok(Step::Took { rows, values })
    }

    fn plain_value_bits(&self) -> u64 {
        match (self.dict.is_fallback(), &self.fallback) {
            (true, Fallback::Plain | Fallback::Split(_)) => 8 * self.config.width as u64,
            _ => 0,
        }
    }

    fn check_due(&self) -> bool {
        self.dict.check_due()
    }

    fn check(&mut self) -> Decision {
        self.dict.check()
    }

    fn switch_to_fallback(&mut self) {
        self.dict.switch_to_fallback();
    }

    fn discard_dictionary(&mut self) {
        self.dict.discard();

        if let Some(keyed) = &mut self.keyed {
            keyed.remap.clear();
        }

        self.page.clear();
        self.page_nans = 0;
        self.page_keyed = false;
    }

    fn estimated_page_bytes(&self, values: usize) -> usize {
        if !self.dict.is_fallback() {
            return self.dict.keys_bound();
        }

        match &self.fallback {
            Fallback::Delta { encoder, .. } => encoder.estimated_len(),
            _ => values * self.config.width,
        }
    }

    /// Accounts for the trailing slack reserved by narrowed decimal PLAIN
    /// encoders that emit overlapping 16-byte stores.
    fn encoded_page_bound(&self, values: usize) -> usize {
        match &self.fallback {
            Fallback::Plain if self.dict.is_fallback() && values > 0 => {
                self.estimated_page_bytes(values) + self.input.plain_slack
            }
            _ => self.estimated_page_bytes(values),
        }
    }

    fn estimated_dictionary_bytes(&self) -> usize {
        self.dict.page_len()
    }

    fn header_value_len(&self) -> Option<usize> {
        self.config.header_statistics.then_some(self.config.width)
    }

    fn encode_page(
        &mut self,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        let encoding = if self.dict.is_fallback() {
            self.dict.fallback_page_written();
            self.encode_fallback(segments, out)?;
            self.fallback.encoding()
        } else {
            self.merge_key_min_max();
            self.dict.encode_keys(out)?;
            Encoding::RLE_DICTIONARY
        };

        let stats = self.page_stats(null_count as u64);
        self.page.clear();
        self.page_nans = 0;

        Ok(ValuesPage {
            encoding,
            stats,
            unencoded_bytes: None,
        })
    }

    fn borrow_page<'a>(
        &mut self,
        segments: &'a [Segment],
        null_count: usize,
    ) -> Result<Option<(Borrowed<'a>, ValuesPage)>> {
        if !self.dict.is_fallback() || !matches!(self.fallback, Fallback::Plain) {
            return Ok(None);
        }

        let Some(borrow) = self.input.borrow else {
            return Ok(None);
        };

        let [s] = segments else {
            return Ok(None);
        };

        if s.nulls > 0 || s.array.is_keyed() {
            return Ok(None);
        }

        let bytes = borrow(s.array.as_flat()?, s.offset, s.len)?;
        self.dict.fallback_page_written();

        if let Some((min_max, _)) = self.min_max
            && self.config.statistics != StatisticsLevel::None
        {
            self.page_nans = min_max(bytes.bytes(), self.config.width, &mut self.page);
        }

        if let Some(hashes) = &mut self.hashes {
            hashes.insert_fixed(bytes.bytes(), self.config.width)?;
        }

        let stats = self.page_stats(null_count as u64);
        self.page.clear();
        self.page_nans = 0;

        Ok(Some((
            bytes,
            ValuesPage {
                encoding: Encoding::PLAIN,
                stats,
                unencoded_bytes: None,
            },
        )))
    }

    fn dictionary_page(&self) -> Option<(&[u8], usize)> {
        self.dict.dictionary_page()
    }

    fn index_order(&self) -> IndexOrder {
        self.min_max
            .map_or(bytes_greater, |(_, order)| order.index_order())
    }

    fn is_float(&self) -> bool {
        matches!(self.min_max, Some((_, Order::Float16)))
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        let length = self.config.truncation.and_then(|(s, _)| s);
        let encoding = if signed {
            par1_format::statistics::MinMaxEncoding::CurrentAndDeprecated
        } else {
            par1_format::statistics::MinMaxEncoding::Current
        };
        let stats = truncated_statistics(self.chunk.get(), null_count, length, false, distinct)
            .with_nan_count(self.chunk_nans.take())
            .with_min_max_encoding(encoding);

        self.chunk.clear();
        stats
    }

    fn set_hashes(&mut self, hashes: Box<ChunkHashes>) {
        self.hashes = Some(hashes);
    }

    fn hashes(&self) -> Option<&ChunkHashes> {
        self.hashes.as_deref()
    }

    fn take_summary(&mut self, bloom: bool) -> Result<ChunkSummary> {
        let Some(hashes) = &mut self.hashes else {
            return Ok(ChunkSummary::default());
        };

        let (dictionary, width) = (self.dict.dictionary_page(), self.config.width);
        hashes.finish(bloom, dictionary.map(|(_, n)| n), |h| match dictionary {
            Some((values, _)) => h.insert_fixed(values, width),
            None => Ok(()),
        })
    }

    fn reset(&mut self) {
        if let Some(hashes) = &mut self.hashes {
            hashes.clear();
        }

        self.dict.reset();
        self.fallback.clear();

        if let Some(keyed) = &mut self.keyed {
            keyed.remap.clear();
        }

        self.page.clear();
        self.page_nans = 0;
        self.page_keyed = false;
        self.chunk.clear();
        self.chunk_nans = None;
    }
}
