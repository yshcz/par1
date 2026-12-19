//! `FIXED_LEN_BYTE_ARRAY` columns: dictionary encoding with
//! [`FlbaDictionary`], falling back to PLAIN, `BYTE_STREAM_SPLIT` or
//! `DELTA_BYTE_ARRAY`.
//!
//! PLAIN pages are encoded straight from the input values into the page buffer
//! and their statistics computed from the encoded bytes. Dictionary and
//! `DELTA_BYTE_ARRAY` steps gather the PLAIN values of up to a check interval
//! of rows (borrowing fixed-size binary and `Float16` without nulls, and
//! interning 16-byte decimals without nulls as their `i128`s);
//! `DELTA_BYTE_ARRAY` steps compute page statistics from the same bytes, and so
//! do `BYTE_STREAM_SPLIT` pages for each segment. Dictionary-encoded pages take
//! their min and max from the distinct values they refer to when few distinct
//! keys are present, except for `Float16`, whose NaNs are counted per row.

/// Calls `$f::<W>` with the literal `W` that equals `$w`, among `$n`, or
/// returns `None`.
macro_rules! by_width {
    ($w:expr, $f:ident, [$($n:literal),*]) => {
        match $w {
            $($n => Some($f::<$n> as _),)*
            _ => None,
        }
    };
}

pub(crate) mod dict;
mod input;
mod stats;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{ColumnDescriptor, ColumnPath};
use par1_format::statistics::Statistics;
use par1_format::types::Encoding;
use par1_ir::schema::IrType;
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::DeltaByteArrayEncoder;
use par1_kernel::validity::valid_runs;

use super::bloom::ChunkHashes;
use super::byte::stats::{ByteMinMax, Order, truncate_max, truncate_min, truncated_statistics};
use super::dict_input::{Cached, KeyedLeafView, Remap, keyed_state, keyed_values};
use super::dictionary::{AbandonPolicy, Dictionary};
use super::encoding::{delta_layout, fallback_encoding};
use super::fixed::{FallbackEncoding, FixedCodec, FixedColumnEncoder, PageObserver};
use super::input::{Borrowed, mask_window};
use super::values::{PageStats, mark_seen_keys, min_max_encoding, page_row_limit, plain_page_rows};
use crate::leaf::{FlatValuesView, LeafColumnData};
use crate::options::{StatisticsLevel, WriteOptions};
use crate::stats::{IndexOrder, bytes_greater};
use dict::{FlbaDictionary, max_probe_len};
use input::{FlbaInput, fsb_width};
use stats::MinMaxFn;

type Fallback = FallbackEncoding<DeltaByteArrayEncoder>;

/// Encoder of the values of a `FIXED_LEN_BYTE_ARRAY` column.
pub(crate) type FlbaEncoder = FixedColumnEncoder<FlbaCodec>;

fn resolve_input(
    data_type: &IrType,
    descr: &ColumnDescriptor,
) -> Option<(usize, FlbaInput, Option<Order>, bool)> {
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
    let fixed_size_binary = matches!(data_type, IrType::FixedSizeBinary(_) | IrType::Uuid);
    Some((width, input, order, fixed_size_binary))
}

/// Whether `data_type` (or a dictionary of it) can be encoded into `descr`
/// under `props` as `FIXED_LEN_BYTE_ARRAY`, without allocating encoder state.
pub(crate) fn is_supported(
    data_type: &IrType,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> bool {
    resolve_input(data_type, descr).is_some()
        && matches!(
            fallback_encoding(descr, props),
            Encoding::PLAIN | Encoding::BYTE_STREAM_SPLIT | Encoding::DELTA_BYTE_ARRAY
        )
}

fn new_fallback(descr: &ColumnDescriptor, props: &WriteOptions, width: usize) -> Option<Fallback> {
    Some(match fallback_encoding(descr, props) {
        Encoding::PLAIN => Fallback::Plain,
        Encoding::BYTE_STREAM_SPLIT => {
            Fallback::Split(ByteStreamSplitEncoder::try_new(width).ok()?)
        }
        Encoding::DELTA_BYTE_ARRAY => Fallback::new_delta(
            DeltaByteArrayEncoder::new(delta_layout::<i32>(descr, props)),
            props.column_data_page_bytes(descr.path()),
        ),
        _ => return None,
    })
}

/// Cached PLAIN entries of dictionary input and their Parquet dictionary remap.
#[derive(Debug, Default)]
struct Keyed {
    entries: Cached,
    physical: Vec<u8>,
    remap: Remap,
    /// PLAIN values of entries queued for interning.
    pending: Vec<u8>,
}

impl Keyed {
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

    fn gather(
        &mut self,
        array: KeyedLeafView<'_>,
        input: FlbaInput,
        offset: usize,
        len: usize,
        width: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if let Some(append_keys) = input.append_keys {
            return append_keys(
                array.values,
                &array.keys[offset..offset + len],
                mask_window(array.nulls, offset, len)?,
                out,
            );
        }
        self.load(array, input)?;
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

pub(crate) struct FlbaObserver {
    width: usize,
    /// Kernel and value order; `None` for types without min/max ordering.
    min_max: Option<(MinMaxFn, Order)>,
    statistics: StatisticsLevel,
    header_statistics: bool,
    /// Optional truncation lengths for header/chunk statistics and column index.
    truncation: Option<(Option<usize>, Option<usize>)>,
    page: ByteMinMax,
    page_nans: u64,
    page_keyed: bool,
    seen: Vec<bool>,
    scratch: Vec<u8>,
    chunk: ByteMinMax,
    chunk_nans: Option<u64>,
}

impl FlbaObserver {
    fn new(
        width: usize,
        order: Option<Order>,
        descr: &ColumnDescriptor,
        path: &ColumnPath,
        props: &WriteOptions,
    ) -> Self {
        let statistics = props.column_statistics(path);
        // Only plain unannotated FIXED_LEN_BYTE_ARRAY columns truncate bounds;
        // annotated types (Decimal, Float16, UUID, etc.) keep exact fixed-width
        // statistics per parquet-java's BinaryTruncator.
        let truncate = descr.logical_type().is_none() && descr.converted_type().is_none();
        Self {
            width,
            min_max: order.map(|o| (o.kernel(width), o)),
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
            page: ByteMinMax::default(),
            page_nans: 0,
            page_keyed: false,
            seen: Vec::new(),
            scratch: Vec::new(),
            chunk: ByteMinMax::default(),
            chunk_nans: None,
        }
    }

    fn active_min_max(&self) -> Option<(MinMaxFn, Order)> {
        (self.statistics != StatisticsLevel::None)
            .then_some(self.min_max)
            .flatten()
    }
}

impl PageObserver for FlbaObserver {
    type Values = [u8];
    type Interner = FlbaDictionary;

    fn header_value_len(&self) -> Option<usize> {
        self.header_statistics.then_some(self.width)
    }

    fn index_order(&self) -> IndexOrder {
        self.min_max
            .map_or(bytes_greater, |(_, order)| order.index_order())
    }

    fn is_float(&self) -> bool {
        matches!(self.min_max, Some((_, Order::Float16)))
    }

    fn observe_plain_bytes(&mut self, bytes: &[u8]) {
        if let Some((min_max, _)) = self.active_min_max() {
            self.page_nans += min_max(bytes, self.width, &mut self.page);
        }
    }

    fn observe_values(&mut self, values: &[u8]) {
        self.observe_plain_bytes(values);
    }

    fn finish_dict_page(&mut self, dict: &Dictionary<Self::Interner>) {
        if !std::mem::take(&mut self.page_keyed) {
            return;
        }
        let Some((min_max, _)) = self.min_max else {
            return;
        };

        let width = self.width;
        let keys = dict.keys.as_slice();
        let distinct = dict.values.len();
        let page = dict.values.page_bytes();
        self.scratch.clear();

        let values = if 2 * distinct < keys.len() {
            let seen = mark_seen_keys(&mut self.seen, distinct, keys);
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
                let at = k as usize * width;
                self.scratch.extend_from_slice(&page[at..at + width]);
            }
            self.scratch.as_slice()
        };

        self.page_nans += min_max(values, width, &mut self.page);
    }

    fn take_page_stats(&mut self, null_count: u64) -> Option<PageStats> {
        let nans = std::mem::take(&mut self.page_nans);
        self.page_keyed = false;
        let stats = self.min_max.and_then(|(_, order)| {
            let (min, max) = self.page.get()?;
            self.chunk.merge(min, max, order);
            let nan_count = (order == Order::Float16).then_some(nans);
            if let Some(n) = nan_count {
                *self.chunk_nans.get_or_insert(0) += n;
            }
            let (stats_len, index_len) = self.truncation.unwrap_or((None, None));
            let header = self.header_statistics.then(|| {
                truncated_statistics(Some((min, max)), null_count, stats_len, false, None)
                    .with_nan_count(nan_count)
            });
            Some(PageStats {
                min: truncate_min(min, index_len, false).0,
                max: truncate_max(max, index_len, false).0,
                nan_count,
                header,
            })
        });
        self.page.clear();
        stats
    }

    fn clear_page(&mut self) {
        self.page.clear();
        self.page_nans = 0;
        self.page_keyed = false;
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        let length = self.truncation.and_then(|(s, _)| s);
        let stats = truncated_statistics(self.chunk.get(), null_count, length, false, distinct)
            .with_nan_count(self.chunk_nans.take())
            .with_min_max_encoding(min_max_encoding(signed));
        self.chunk.clear();
        stats
    }

    fn reset(&mut self) {
        self.clear_page();
        self.chunk.clear();
        self.chunk_nans = None;
    }
}

pub(crate) struct FlbaCodec {
    input: FlbaInput,
    width: usize,
    fixed_size_binary: bool,
    keyed: Option<Box<Keyed>>,
    scratch: Vec<u8>,
}

impl FixedColumnEncoder<FlbaCodec> {
    /// Returns the encoder for `data_type` stored in `descr`, or `None` if this
    /// writer cannot encode that combination.
    pub(crate) fn try_new(
        data_type: &IrType,
        descr: &ColumnDescriptor,
        props: &WriteOptions,
    ) -> Option<Self> {
        let (width, input, order, fixed_size_binary) = resolve_input(data_type, descr)?;
        let path = descr.path();
        let fallback = new_fallback(descr, props, width)?;
        let fallback_rows = match fallback {
            Fallback::Delta(_) => page_row_limit(props, path),
            _ => plain_page_rows(props, path, 8 * width),
        };
        let codec = FlbaCodec {
            input,
            width,
            fixed_size_binary,
            keyed: None,
            scratch: Vec::new(),
        };
        let policy = AbandonPolicy::of(descr, props);
        let dict = Dictionary::new(
            FlbaDictionary::new(width),
            props,
            path,
            max_probe_len(width),
            policy,
        );
        let observer = FlbaObserver::new(width, order, descr, path, props);
        Some(Self::new(codec, fallback_rows, dict, fallback, observer))
    }
}

impl FlbaCodec {
    fn keyed_step(
        &mut self,
        dict: &mut Dictionary<FlbaDictionary>,
        observer: &mut FlbaObserver,
        array: KeyedLeafView<'_>,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let width = self.width;
        let keyed = &mut **self.keyed.get_or_insert_with(Box::default);
        if self.input.append_keys.is_none() {
            keyed.load(array, self.input)?;
        }

        if let Some((min_max, order)) = observer.active_min_max() {
            if order == Order::Float16 {
                self.scratch.clear();
                keyed.gather(array, self.input, offset, rows, width, &mut self.scratch)?;
                observer.page_nans += min_max(&self.scratch, width, &mut observer.page);
            } else {
                observer.page_keyed = true;
            }
        }

        let Keyed {
            physical,
            remap,
            pending,
            ..
        } = keyed;

        let append_keys = self.input.append_keys;
        remap.map(array, offset, rows, &mut dict.keys, |entries, out| {
            pending.clear();
            if let Some(append_keys) = append_keys {
                append_keys(array.values, entries, None, pending)?;
            } else {
                for &k in entries {
                    let at = k as usize * width;
                    pending.extend_from_slice(&physical[at..at + width]);
                }
            }
            dict.values.intern(pending, out)
        })
    }
}

impl FixedCodec for FlbaCodec {
    type Values = [u8];
    type Interner = FlbaDictionary;
    type Delta = DeltaByteArrayEncoder;
    type Observer = FlbaObserver;

    fn debug_name(&self) -> &'static str {
        "FlbaEncoder"
    }

    fn width(&self) -> usize {
        self.width
    }

    fn plain_slack(&self) -> usize {
        self.input.plain_slack
    }

    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        let values = match array.as_keyed() {
            None => array.as_flat()?,
            Some(dict) => dict.values,
        };
        self.input.append(values, 0, 0, 0, &mut Vec::new())?;
        if let Some(check) = self.input.check {
            check(array)?;
        }
        if self.fixed_size_binary {
            let width = fsb_width(values)?;
            if width != self.width {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Incompatible type: column expects values of {} bytes, got {width}",
                    self.width
                )));
            }
        }
        Ok(())
    }

    fn dict_step(
        &mut self,
        dict: &mut Dictionary<Self::Interner>,
        observer: &mut Self::Observer,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
    ) -> Result<()> {
        if let Some(keyed) = array.as_keyed() {
            return self.keyed_step(dict, observer, keyed, offset, rows);
        }

        let flat = array.as_flat()?;
        let has_nulls = values < rows;
        let mut per_row = None;
        if let Some((min_max, order)) = observer.active_min_max() {
            // NaNs are counted per row; otherwise defer to distinct referenced
            // keys while the dictionary stays small relative to the page cap.
            if order != Order::Float16 && 2 * dict.values.len() < dict.page_value_cap() {
                observer.page_keyed = true;
            } else {
                per_row = Some(min_max);
            }
        }

        match self.input.native {
            Some(native) if !has_nulls && per_row.is_none() => {
                let native = native(flat, offset, rows)?;
                dict.values.intern_i128(native, &mut dict.keys)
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
                debug_assert_eq!(bytes.len(), values * self.width);
                if let Some(min_max) = per_row {
                    observer.page_nans += min_max(bytes, self.width, &mut observer.page);
                }
                dict.values.intern(bytes, &mut dict.keys)
            }
        }
    }

    fn with_gathered_values<R>(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let bytes = if let (Some(keyed), Some(dict)) =
            (keyed_state(&mut self.keyed, array), array.as_keyed())
        {
            self.scratch.clear();
            keyed.gather(
                dict,
                self.input,
                offset,
                rows,
                self.width,
                &mut self.scratch,
            )?;
            self.scratch.as_slice()
        } else {
            let flat = array.as_flat()?;
            match self.input.borrow {
                Some(borrow) if values == rows => borrow(flat, offset, rows)?.bytes(),
                _ => {
                    self.scratch.clear();
                    self.input
                        .append(flat, offset, rows, values, &mut self.scratch)?;
                    self.scratch.as_slice()
                }
            }
        };
        f(bytes)
    }

    fn append_plain_segment(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match array.as_keyed() {
            None => self
                .input
                .append(array.as_flat()?, offset, rows, values, out),
            Some(dict) => {
                let keyed = &mut **self.keyed.get_or_insert_with(Box::default);
                keyed.gather(dict, self.input, offset, rows, self.width, out)
            }
        }
    }

    fn borrow_plain<'a>(
        &self,
        array: FlatValuesView<'a>,
        offset: usize,
        len: usize,
    ) -> Result<Option<Borrowed<'a>>> {
        match self.input.borrow {
            Some(borrow) => borrow(array, offset, len).map(Some),
            None => Ok(None),
        }
    }

    fn put_split(
        split: &mut ByteStreamSplitEncoder,
        out: &mut Vec<u8>,
        values: &[u8],
    ) -> Result<()> {
        split.put(out, values)
    }

    fn put_delta(
        width: usize,
        encoder: &mut DeltaByteArrayEncoder,
        staged: &mut Vec<u8>,
        values: &[u8],
    ) -> Result<()> {
        encoder.put_fixed(staged, values, width)
    }

    fn hash_values(width: usize, hashes: &mut ChunkHashes, values: &[u8]) -> Result<()> {
        hashes.insert_fixed(values, width)
    }

    fn clear_remap(&mut self) {
        if let Some(keyed) = &mut self.keyed {
            keyed.remap.clear();
        }
    }
}
