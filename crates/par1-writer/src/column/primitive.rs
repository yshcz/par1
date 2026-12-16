//! Primitive arrays in `INT32`, `INT64`, `FLOAT` and `DOUBLE` columns:
//! dictionary encoding with [`FixedDictionary`], falling back to PLAIN,
//! `BYTE_STREAM_SPLIT` or `DELTA_BINARY_PACKED`.
//!
//! Each dictionary step gathers the valid physical values of up to a check
//! interval of rows into one slice (the input values themselves when they
//! need no conversion and have no nulls), finds their min / max in one
//! vectorized pass, and interns the slice with that range as the hint for
//! the direct table. The same min / max make the page statistics, so the
//! values are read once for both. `DELTA_BINARY_PACKED` steps encode the
//! gathered slice in the same way, and `BYTE_STREAM_SPLIT` pages gather
//! each segment when the page is encoded.

use par1_format::errors::Result;
use par1_format::schema::{ColumnDescriptor, ColumnPath};
use par1_format::statistics::{StatValue, Statistics};
use par1_format::types::{Encoding, PhysicalType, SortOrder};
use par1_ir::buffer::RawBuf;
use par1_ir::column::{Int256 as IrInt256, Scalar};
use par1_ir::schema::{IrType, TimeUnit};

use super::bloom::ChunkHashes;
use super::dict_input::{Cached, KeyedLeafView, Remap, keyed_state, keyed_values};
use super::dictionary::{AbandonPolicy, Dictionary};
use super::encoding::{delta_layout, fallback_encoding};
use super::fixed::{FallbackEncoding, FixedCodec, FixedColumnEncoder, PageObserver};
use super::input::Borrowed;
#[cfg(target_endian = "little")]
use super::input::borrow_raw;
use super::values::{
    AppendFn, PageStats, ValueEncoder, mark_seen_keys, min_max_encoding, page_row_limit,
    plain_page_rows,
};
use crate::column::{known_mask_window, mask_window};
use crate::leaf::{FlatValuesView, LeafColumnData};
use crate::options::{StatisticsLevel, WriteOptions};
use crate::stats::{IndexOrder, MinMax, StatsValue, le_order};
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::{DeltaBitPackEncoder, DeltaInt};
use par1_kernel::dict::{FixedDictionary, FixedValue};
use par1_kernel::plain::{self, PlainValue};
use par1_kernel::validity::{compact_mask_copy_into, valid_runs};

/// Probe length, in buckets, that signals colliding input, abandoning the
/// dictionary. The table picks new hash multipliers first.
const MAX_PROBE_LEN: usize = 32;

/// Returns the valid physical values of `array[offset..offset + len]`: the
/// array's own values if they need no conversion and the range has no nulls,
/// else the values written to the scratch vector. The `bool` says whether
/// the range has any nulls.
pub(crate) type GatherFn<P> =
    for<'a> fn(FlatValuesView<'a>, usize, usize, bool, &'a mut Vec<P>) -> Result<&'a [P]>;

/// Returns the PLAIN bytes of `array[offset..offset + len]`, which has no
/// nulls, if the array stores them as they are.
type BorrowFn = for<'a> fn(FlatValuesView<'a>, usize, usize) -> Result<Option<Borrowed<'a>>>;

/// The kernels reading one input type into physical values `P`.
#[derive(Clone, Copy)]
pub(crate) struct Kernels<P> {
    append: AppendFn,
    gather: GatherFn<P>,
    borrow: Option<BorrowFn>,
}

/// Integer bit-storage backing both integer and float primitive columns.
///
/// `FLOAT` and `DOUBLE` columns reinterpret their values as `i32` / `i64` so
/// dictionary, PLAIN, `BYTE_STREAM_SPLIT`, and bloom paths share a single
/// monomorphization per width; `is_float` only gates statistics semantics and
/// disallows `DELTA_BINARY_PACKED`.
pub(crate) trait PhysicalValue:
    StatsValue + FixedValue + DeltaInt + Scalar + Default
{
    type Float: StatsValue;

    fn from_float(v: Self::Float) -> Self;
    fn to_float(self) -> Self::Float;

    fn min_max_mode(bytes: &[u8], unsigned: bool, is_float: bool) -> Option<(Self, Self, u64)> {
        if is_float {
            Self::Float::min_max(bytes, false)
                .map(|(lo, hi, n)| (Self::from_float(lo), Self::from_float(hi), n))
        } else {
            Self::min_max(bytes, unsigned)
        }
    }

    fn min_max_values_mode(
        values: &[Self],
        unsigned: bool,
        is_float: bool,
    ) -> Option<(Self, Self, u64)> {
        if is_float {
            const {
                assert!(size_of::<Self>() == size_of::<Self::Float>());
                assert!(align_of::<Self>() == align_of::<Self::Float>());
            }
            // SAFETY: `Self` (`i32`/`i64`) and `Self::Float` (`f32`/`f64`) are
            // padding-free scalars of identical size and alignment with all
            // bit patterns valid.
            let floats = unsafe {
                std::slice::from_raw_parts(values.as_ptr().cast::<Self::Float>(), values.len())
            };
            Self::Float::min_max_values(floats, false)
                .map(|(lo, hi, n)| (Self::from_float(lo), Self::from_float(hi), n))
        } else {
            Self::min_max_values(values, unsigned)
        }
    }

    fn update_min_max(
        acc: &mut MinMax<Self>,
        min: Self,
        max: Self,
        unsigned: bool,
        is_float: bool,
    ) {
        if is_float {
            let mut f = MinMax {
                min: acc.min.map(Self::to_float),
                max: acc.max.map(Self::to_float),
            };
            f.update(min.to_float(), max.to_float(), false);
            acc.min = f.min.map(Self::from_float);
            acc.max = f.max.map(Self::from_float);
        } else {
            acc.update(min, max, unsigned);
        }
    }

    fn to_stat(self, is_float: bool) -> StatValue {
        if is_float {
            self.to_float().into()
        } else {
            self.into()
        }
    }

    fn index_order(unsigned: bool, is_float: bool) -> IndexOrder {
        if is_float {
            le_order::<Self::Float>(false)
        } else {
            le_order::<Self>(unsigned)
        }
    }
}

impl PhysicalValue for i32 {
    type Float = f32;

    fn from_float(v: f32) -> Self {
        v.to_bits() as Self
    }

    fn to_float(self) -> f32 {
        f32::from_bits(self as u32)
    }
}

impl PhysicalValue for i64 {
    type Float = f64;

    fn from_float(v: f64) -> Self {
        v.to_bits() as Self
    }

    fn to_float(self) -> f64 {
        f64::from_bits(self as u64)
    }
}

type Fallback<D> = FallbackEncoding<DeltaBitPackEncoder<D>>;

fn fallback_supported(is_float: bool, descr: &ColumnDescriptor, props: &WriteOptions) -> bool {
    match fallback_encoding(descr, props) {
        Encoding::PLAIN | Encoding::BYTE_STREAM_SPLIT => true,
        Encoding::DELTA_BINARY_PACKED => !is_float,
        _ => false,
    }
}

/// The fallback of the column `descr`, or `None` for an encoding this
/// writer cannot write it in.
fn new_fallback<D: DeltaInt>(
    width: usize,
    is_float: bool,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> Option<Fallback<D>> {
    Some(match fallback_encoding(descr, props) {
        Encoding::PLAIN => Fallback::Plain,
        Encoding::BYTE_STREAM_SPLIT => {
            Fallback::Split(ByteStreamSplitEncoder::try_new(width).ok()?)
        }
        Encoding::DELTA_BINARY_PACKED if !is_float => Fallback::new_delta(
            DeltaBitPackEncoder::new(delta_layout::<D>(descr, props)),
            props.column_data_page_bytes(descr.path()),
        ),
        _ => return None,
    })
}

/// The entries of a dictionary array, as
/// physical values, and their Parquet dictionary keys.
#[derive(Debug, Default)]
struct Keyed<P> {
    entries: Cached,
    physical: Vec<P>,
    remap: Remap,
    /// Physical values of the entries being interned.
    pending: Vec<P>,
}

impl<P: PhysicalValue> Keyed<P> {
    /// Converts the entries of the dictionary of `array`, unless they are
    /// those of the last one.
    fn load(&mut self, array: KeyedLeafView<'_>, gather: GatherFn<P>) -> Result<()> {
        let values = array.values;

        if self.entries.is_of(values) {
            return Ok(());
        }

        let mut scratch = std::mem::take(&mut self.pending);
        let result = gather(values, 0, values.len(), false, &mut scratch).map(|p| {
            self.physical.clear();
            self.physical.extend_from_slice(p);
        });

        self.pending = scratch;

        if result.is_err() {
            self.entries.clear();
        }

        result
    }

    /// Writes the physical values of the valid rows `offset..offset + len`
    /// of `array` to `out`, and returns them.
    fn gather<'a>(
        &self,
        array: KeyedLeafView<'_>,
        offset: usize,
        len: usize,
        out: &'a mut Vec<P>,
    ) -> Result<&'a [P]> {
        let keys = &array.keys[offset..offset + len];
        let physical = self.physical.as_slice();
        out.clear();

        for (s, e) in valid_runs(mask_window(array.nulls, offset, len)?, len) {
            out.extend(keys[s..e].iter().map(|&k| physical[k as usize]));
        }

        Ok(out)
    }
}

/// Encoder of a fixed-width physical type stored as `P`, reading one input type.
#[cfg(test)]
type PrimitiveEncoder<P> = FixedColumnEncoder<PrimitiveCodec<P>>;

struct PrimitiveObserver<P: PhysicalValue> {
    unsigned: bool,
    is_float: bool,
    statistics: StatisticsLevel,
    header_statistics: bool,
    page: MinMax<P>,
    page_nans: u64,
    /// Whether the open dictionary-encoded page's distinct key min/max still
    /// need to be merged into `page` when the page closes.
    page_keyed: bool,
    seen: Vec<bool>,
    scratch: Vec<P>,
    chunk: MinMax<P>,
    chunk_nans: Option<u64>,
}

impl<P: PhysicalValue> PrimitiveObserver<P> {
    fn new(unsigned: bool, is_float: bool, path: &ColumnPath, props: &WriteOptions) -> Self {
        let statistics = props.column_statistics(path);
        Self {
            unsigned,
            is_float,
            statistics,
            header_statistics: statistics == StatisticsLevel::Page
                && props.column_page_header_statistics(path),
            page: MinMax::default(),
            page_nans: 0,
            page_keyed: false,
            seen: Vec::new(),
            scratch: Vec::new(),
            chunk: MinMax::default(),
            chunk_nans: None,
        }
    }

    fn record_min_max(&mut self, min: P, max: P, nans: u64) {
        P::update_min_max(&mut self.page, min, max, self.unsigned, self.is_float);
        self.page_nans += nans;
    }

    fn mark_keyed(&mut self) {
        if self.statistics != StatisticsLevel::None {
            self.page_keyed = true;
        }
    }
}

impl<P: PhysicalValue> PageObserver for PrimitiveObserver<P> {
    type Values = [P];
    type Interner = FixedDictionary<P::Bits>;

    fn header_value_len(&self) -> Option<usize> {
        self.header_statistics.then_some(P::WIDTH)
    }

    fn index_order(&self) -> IndexOrder {
        P::index_order(self.unsigned, self.is_float)
    }

    fn is_float(&self) -> bool {
        self.is_float
    }

    fn observe_plain_bytes(&mut self, bytes: &[u8]) {
        if self.statistics != StatisticsLevel::None
            && let Some((min, max, nans)) = P::min_max_mode(bytes, self.unsigned, self.is_float)
        {
            self.record_min_max(min, max, nans);
        }
    }

    fn observe_values(&mut self, values: &[P]) {
        if self.statistics != StatisticsLevel::None
            && let Some((min, max, nans)) =
                P::min_max_values_mode(values, self.unsigned, self.is_float)
        {
            self.record_min_max(min, max, nans);
        }
    }

    fn finish_dict_page(&mut self, dict: &Dictionary<Self::Interner>) {
        if !std::mem::take(&mut self.page_keyed) {
            return;
        }

        let keys = dict.keys.as_slice();
        let distinct = dict.values.len();
        let page = dict.values.page_bytes();
        let value = |k: u32| {
            let at = k as usize * P::WIDTH;
            P::from_le(&page[at..at + P::WIDTH])
        };

        self.scratch.clear();
        if 2 * distinct < keys.len() {
            // One store per value, after which each distinct key is read once.
            let seen = mark_seen_keys(&mut self.seen, distinct, keys);
            let referred = (0..distinct as u32).filter(|&k| seen[k as usize]);
            self.scratch.extend(referred.map(value));
        } else {
            self.scratch.extend(keys.iter().map(|&k| value(k)));
        }

        if let Some((min, max, _)) = P::min_max_values(&self.scratch, self.unsigned) {
            self.page.update(min, max, self.unsigned);
        }
    }

    fn take_page_stats(&mut self, null_count: u64) -> Option<PageStats> {
        let page = std::mem::take(&mut self.page);
        let nans = std::mem::take(&mut self.page_nans);
        self.page_keyed = false;
        if self.statistics == StatisticsLevel::None {
            return None;
        }
        let (min, max) = page.min.zip(page.max)?;
        P::update_min_max(&mut self.chunk, min, max, self.unsigned, self.is_float);
        let nan_count = self.is_float.then_some(nans);
        if let Some(n) = nan_count {
            *self.chunk_nans.get_or_insert(0) += n;
        }
        let header = self.header_statistics.then(|| {
            Statistics::new(
                Some(min.to_stat(self.is_float)),
                Some(max.to_stat(self.is_float)),
            )
            .with_null_count(Some(null_count))
            .with_nan_count(nan_count)
        });
        Some(PageStats {
            min: min.to_le_vec(),
            max: max.to_le_vec(),
            nan_count,
            header,
        })
    }

    fn clear_page(&mut self) {
        self.page = MinMax::default();
        self.page_nans = 0;
        self.page_keyed = false;
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        let chunk = std::mem::take(&mut self.chunk);
        let is_float = self.is_float;
        let (min, max) = (
            chunk.min.map(|v| v.to_stat(is_float)),
            chunk.max.map(|v| v.to_stat(is_float)),
        );
        Statistics::new(min, max)
            .with_distinct_count(distinct)
            .with_null_count(Some(null_count))
            .with_nan_count(self.chunk_nans.take())
            .with_min_max_encoding(min_max_encoding(signed))
    }

    fn reset(&mut self) {
        self.chunk = MinMax::default();
        self.chunk_nans = None;
        self.clear_page();
    }
}

struct PrimitiveCodec<P: PhysicalValue> {
    kernels: Kernels<P>,
    unsigned: bool,
    is_float: bool,
    /// For dictionary input, allocated on its first batch.
    keyed: Option<Box<Keyed<P>>>,
    /// Gathered or converted values of one step or `BYTE_STREAM_SPLIT` segment.
    scratch: Vec<P>,
}

impl<P: PhysicalValue> PrimitiveCodec<P> {
    fn new_encoder(
        kernels: Kernels<P>,
        unsigned: bool,
        is_float: bool,
        fallback: Fallback<P>,
        policy: AbandonPolicy,
        path: &ColumnPath,
        props: &WriteOptions,
    ) -> FixedColumnEncoder<Self> {
        let fallback_rows = match fallback {
            Fallback::Delta(_) => page_row_limit(props, path),
            _ => plain_page_rows(props, path, 8 * P::WIDTH),
        };
        let codec = Self {
            kernels,
            unsigned,
            is_float,
            keyed: None,
            scratch: Vec::new(),
        };
        let dict = Dictionary::new(FixedDictionary::new(), props, path, MAX_PROBE_LEN, policy);
        let observer = PrimitiveObserver::new(unsigned, is_float, path, props);
        FixedColumnEncoder::new(codec, fallback_rows, dict, fallback, observer)
    }

    /// The valid physical values of the rows `offset..offset + len` of
    /// `array`, of plain or dictionary input, see [`GatherFn`].
    fn gather_rows<'a>(
        kernels: Kernels<P>,
        keyed: Option<&mut Keyed<P>>,
        array: &'a LeafColumnData,
        offset: usize,
        len: usize,
        has_nulls: bool,
        scratch: &'a mut Vec<P>,
    ) -> Result<&'a [P]> {
        match (keyed, array.as_keyed()) {
            (Some(keyed), Some(dict)) => {
                keyed.load(dict, kernels.gather)?;
                keyed.gather(dict, offset, len, scratch)
            }
            _ => (kernels.gather)(array.as_flat()?, offset, len, has_nulls, scratch),
        }
    }

    fn keyed_step(
        &mut self,
        dict: &mut Dictionary<FixedDictionary<P::Bits>>,
        observer: &mut PrimitiveObserver<P>,
        array: KeyedLeafView<'_>,
        offset: usize,
        rows: usize,
    ) -> Result<()> {
        let unsigned = self.unsigned;
        let is_float = self.is_float;
        let keyed = &mut **self.keyed.get_or_insert_with(Box::default);
        keyed.load(array, self.kernels.gather)?;

        if is_float {
            if observer.statistics != StatisticsLevel::None {
                // NaNs are counted per row.
                let physical = keyed.gather(array, offset, rows, &mut self.scratch)?;
                observer.observe_values(physical);
            }
        } else {
            observer.mark_keyed();
        }

        let Keyed {
            physical,
            remap,
            pending,
            ..
        } = keyed;

        remap.map(array, offset, rows, &mut dict.keys, |entries, out| {
            pending.clear();
            pending.extend(entries.iter().map(|&k| physical[k as usize]));
            let range = (!is_float)
                .then(|| P::min_max_values(pending, unsigned).map(|(min, max, _)| (min, max)))
                .flatten();
            dict.values.intern(pending, range, out)
        })
    }
}

impl<P: PhysicalValue> FixedCodec for PrimitiveCodec<P> {
    type Values = [P];
    type Interner = FixedDictionary<P::Bits>;
    type Delta = DeltaBitPackEncoder<P>;
    type Observer = PrimitiveObserver<P>;

    fn debug_name(&self) -> &'static str {
        "PrimitiveEncoder"
    }

    fn width(&self) -> usize {
        P::WIDTH
    }

    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        let array = match array.as_keyed() {
            None => array.as_flat()?,
            Some(dict) => dict.values,
        };
        (self.kernels.append)(array, 0, 0, 0, &mut Vec::new())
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

        let physical = (self.kernels.gather)(
            array.as_flat()?,
            offset,
            rows,
            values < rows,
            &mut self.scratch,
        )?;
        debug_assert_eq!(physical.len(), values);

        if let Some((min, max, nans)) =
            P::min_max_values_mode(physical, self.unsigned, self.is_float)
        {
            observer.record_min_max(min, max, nans);
            let range = (!self.is_float).then_some((min, max));
            dict.values.intern(physical, range, &mut dict.keys)?;
        }
        Ok(())
    }

    fn with_gathered_values<R>(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        f: impl FnOnce(&[P]) -> Result<R>,
    ) -> Result<R> {
        let keyed = keyed_state(&mut self.keyed, array);
        let physical = Self::gather_rows(
            self.kernels,
            keyed,
            array,
            offset,
            rows,
            values < rows,
            &mut self.scratch,
        )?;
        debug_assert_eq!(physical.len(), values);
        f(physical)
    }

    fn append_plain_segment(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match keyed_state(&mut self.keyed, array) {
            None => (self.kernels.append)(array.as_flat()?, offset, rows, values, out),
            keyed => {
                let physical = Self::gather_rows(
                    self.kernels,
                    keyed,
                    array,
                    offset,
                    rows,
                    values < rows,
                    &mut self.scratch,
                )?;
                plain::encode(physical, None, out);
                Ok(())
            }
        }
    }

    fn borrow_plain<'a>(
        &self,
        array: FlatValuesView<'a>,
        offset: usize,
        len: usize,
    ) -> Result<Option<Borrowed<'a>>> {
        match self.kernels.borrow {
            Some(borrow) => borrow(array, offset, len),
            None => Ok(None),
        }
    }

    fn put_split(
        split: &mut ByteStreamSplitEncoder,
        out: &mut Vec<u8>,
        values: &[P],
    ) -> Result<()> {
        split.put_values(out, values)
    }

    fn put_delta(
        _width: usize,
        encoder: &mut DeltaBitPackEncoder<P>,
        staged: &mut Vec<u8>,
        values: &[P],
    ) -> Result<()> {
        encoder.put(staged, values);
        Ok(())
    }

    fn hash_values(_width: usize, hashes: &mut ChunkHashes, values: &[P]) -> Result<()> {
        hashes.insert_plain(values)
    }

    fn clear_remap(&mut self) {
        if let Some(keyed) = &mut self.keyed {
            keyed.remap.clear();
        }
    }
}

trait InputPrimitive {
    const NAME: &'static str;
    type Native: Scalar;

    #[cfg(target_endian = "little")]
    #[inline]
    fn raw(array: FlatValuesView<'_>) -> Result<&RawBuf> {
        array.as_scalar_raw::<Self::Native>(Self::NAME)
    }

    #[inline]
    fn slice(array: FlatValuesView<'_>) -> Result<&[Self::Native]> {
        array.as_scalar_slice::<Self::Native>(Self::NAME)
    }
}

macro_rules! primitives {
    ($($storage:ident : $native:ty),* $(,)?) => {$(
        struct $storage;
        impl InputPrimitive for $storage {
            const NAME: &'static str = stringify!($storage);
            type Native = $native;
        }
    )*};
}

primitives!(
    Int8: i8, Int16: i16, Int32: i32, Int64: i64,
    UInt8: u8, UInt16: u16, UInt32: u32, UInt64: u64,
    Float32: f32, Float64: f64, Int128: i128, Int256: IrInt256,
);

#[inline(never)]
fn append_native_u32(
    array: FlatValuesView<'_>,
    values: &[u32],
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
    plain::encode(&values[offset..offset + len], selection, out);
    Ok(())
}

#[inline(never)]
fn append_native_u64(
    array: FlatValuesView<'_>,
    values: &[u64],
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
    plain::encode(&values[offset..offset + len], selection, out);
    Ok(())
}

/// Appends Arrow values whose native representation is the PLAIN encoding.
fn append_native_values<S>(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
) -> Result<()>
where
    S: InputPrimitive,
    S::Native: PlainValue,
{
    let values = S::slice(array)?;
    if array.is_null_placeholder() || valid == 0 {
        return Ok(());
    }
    match size_of::<S::Native>() {
        4 => {
            const { assert!(size_of::<S::Native>() != 4 || align_of::<S::Native>() == 4) };
            // SAFETY: `S::Native` is a sealed padding-free `Scalar` of size and align 4,
            // and `to_le_bytes` matches `u32::to_le_bytes` for `i32`/`u32`/`f32`.
            let raw =
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) };
            append_native_u32(array, raw, offset, len, valid, out)
        }
        8 => {
            const { assert!(size_of::<S::Native>() != 8 || align_of::<S::Native>() == 8) };
            // SAFETY: `S::Native` is a sealed padding-free `Scalar` of size and align 8,
            // and `to_le_bytes` matches `u64::to_le_bytes` for `i64`/`u64`/`f64`.
            let raw =
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u64>(), values.len()) };
            append_native_u64(array, raw, offset, len, valid, out)
        }
        _ => unreachable!("primitive native widths are 4 or 8"),
    }
}

/// Appends `convert(v)` for the valid Arrow values `v`.
#[inline(always)]
fn append_converted_values<S, P>(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
    valid: usize,
    out: &mut Vec<u8>,
    convert: impl Fn(S::Native) -> P + Copy,
) -> Result<()>
where
    S: InputPrimitive,
    P: PlainValue,
{
    let all = S::slice(array)?;
    if array.is_null_placeholder() || valid == 0 {
        return Ok(());
    }
    let values = &all[offset..offset + len];
    let selection = known_mask_window(array.validity(), offset, len, valid)?;
    const { assert!(size_of::<P::PlainBytes>() == size_of::<P>()) };
    let width = size_of::<P>();
    let total = valid * width;
    let start = out.len();
    out.reserve(total);
    // SAFETY: `out` has capacity for `start + total` bytes and `valid_runs`
    // yields exactly `valid` indices within `0..len`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(start);
        for (s, e) in valid_runs(selection, len) {
            for &v in &values[s..e] {
                dst.cast::<P::PlainBytes>()
                    .write_unaligned(convert(v).plain_bytes());
                dst = dst.add(width);
            }
        }
        debug_assert_eq!(dst.offset_from(out.as_ptr().add(start)) as usize, total);
        out.set_len(start + total);
    }
    Ok(())
}

/// Gathers Arrow values whose bits are already physical values `P`, see [`GatherFn`].
fn gather_native_as<'a, S, P>(
    array: FlatValuesView<'a>,
    offset: usize,
    len: usize,
    has_nulls: bool,
    scratch: &'a mut Vec<P>,
) -> Result<&'a [P]>
where
    S: InputPrimitive,
    P: Scalar,
{
    const {
        assert!(size_of::<S::Native>() == size_of::<P>());
        assert!(align_of::<S::Native>() == align_of::<P>());
    }
    let all = S::slice(array)?;
    if array.is_null_placeholder() || len == 0 {
        return Ok(&[]);
    }
    let raw = &all[offset..offset + len];
    // SAFETY: `S::Native` and `P` are sealed padding-free `Scalar` types with
    // identical size and alignment and all bit patterns valid.
    let values = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<P>(), raw.len()) };

    match mask_window(array.validity().filter(|_| has_nulls), offset, len)? {
        Some(mask) => {
            scratch.clear();
            compact_mask_copy_into(values, mask, scratch);
            Ok(scratch)
        }
        None => Ok(values),
    }
}

/// Gathers `convert(v)` for the valid Arrow values `v`, see [`GatherFn`].
#[inline(always)]
fn gather_converted<'a, S, P>(
    array: FlatValuesView<'a>,
    offset: usize,
    len: usize,
    has_nulls: bool,
    scratch: &'a mut Vec<P>,
    convert: impl Fn(S::Native) -> P + Copy,
) -> Result<&'a [P]>
where
    S: InputPrimitive,
    P: Copy,
{
    let all = S::slice(array)?;
    if array.is_null_placeholder() || len == 0 {
        return Ok(&[]);
    }
    let values = &all[offset..offset + len];
    let mask = mask_window(array.validity().filter(|_| has_nulls), offset, len)?;
    let valid = mask.map_or(len, |m| m.valid_count());
    scratch.clear();
    scratch.reserve(valid);
    // SAFETY: `scratch` has capacity for at least `valid` elements and
    // `valid_runs` yields exactly `valid` indices within `0..len`.
    unsafe {
        let mut dst = scratch.as_mut_ptr();
        for (s, e) in valid_runs(mask, len) {
            for &v in &values[s..e] {
                dst.write(convert(v));
                dst = dst.add(1);
            }
        }
        debug_assert_eq!(dst.offset_from(scratch.as_ptr()) as usize, valid);
        scratch.set_len(valid);
    }

    Ok(scratch)
}

#[cfg(target_endian = "little")]
fn borrow_native<S: InputPrimitive>(
    array: FlatValuesView<'_>,
    offset: usize,
    len: usize,
) -> Result<Option<Borrowed<'_>>> {
    if array.is_null_placeholder() {
        return Ok(None);
    }
    let raw = S::raw(array)?;
    let width = size_of::<S::Native>();
    let start = (array.offset() + offset) * width;
    Ok(Some(borrow_raw(raw, start..start + len * width)))
}

/// The kernels of an Arrow type whose values are physical values.
macro_rules! native {
    ($t:ty) => {
        Kernels {
            append: append_native_values::<$t>,
            gather: gather_native_as::<$t, <$t as InputPrimitive>::Native>,
            #[cfg(target_endian = "little")]
            borrow: Some(borrow_native::<$t>),
            #[cfg(not(target_endian = "little"))]
            borrow: None,
        }
    };
}

/// The kernels of an Arrow type whose values are converted with `$conv`.
macro_rules! converted {
    ($t:ty => $p:ty, $conv:expr) => {{
        fn append(
            array: FlatValuesView<'_>,
            offset: usize,
            len: usize,
            valid: usize,
            out: &mut Vec<u8>,
        ) -> Result<()> {
            append_converted_values::<$t, $p>(array, offset, len, valid, out, $conv)
        }
        fn gather<'a>(
            array: FlatValuesView<'a>,
            offset: usize,
            len: usize,
            has_nulls: bool,
            scratch: &'a mut Vec<$p>,
        ) -> Result<&'a [$p]> {
            gather_converted::<$t, $p>(array, offset, len, has_nulls, scratch, $conv)
        }
        Kernels::<$p> {
            append,
            gather,
            borrow: None,
        }
    }};
}

/// The kernels of an Arrow type whose values have the bits of physical
/// values of another type (zero-copy when non-null).
macro_rules! reinterpreted {
    ($t:ty => $p:ty) => {
        Kernels::<$p> {
            append: append_native_values::<$t>,
            gather: gather_native_as::<$t, $p>,
            #[cfg(target_endian = "little")]
            borrow: Some(borrow_native::<$t>),
            #[cfg(not(target_endian = "little"))]
            borrow: None,
        }
    };
}

/// The INT32 conversion kernels for `data_type`.
fn int32_kernels(data_type: &IrType) -> Option<Kernels<i32>> {
    Some(match data_type {
        IrType::Int8 => converted!(Int8 => i32, |v| v as i32),
        IrType::Int16 => converted!(Int16 => i32, |v| v as i32),
        IrType::Int32 => native!(Int32),
        IrType::UInt8 => converted!(UInt8 => i32, |v| v as i32),
        IrType::UInt16 => converted!(UInt16 => i32, |v| v as i32),
        // Reinterpreted, as the C++ and Rust writers do.
        IrType::UInt32 => reinterpreted!(UInt32 => i32),
        IrType::Date32 => native!(Int32),
        IrType::Date64 => converted!(Int64 => i32, |v| (v / 86_400_000) as i32),
        IrType::Time32(TimeUnit::Second) => native!(Int32),
        IrType::Time32(TimeUnit::Millisecond) => native!(Int32),
        IrType::Decimal32(_, _) => native!(Int32),
        IrType::Decimal64(_, _) => converted!(Int64 => i32, |v| v as i32),
        IrType::Decimal128(_, _) => converted!(Int128 => i32, |v| v as i32),
        IrType::Decimal256(_, _) => {
            converted!(Int256 => i32, |v| v.low as i32)
        }
        _ => return None,
    })
}

/// The INT64 conversion kernels for `data_type`.
fn int64_kernels(data_type: &IrType) -> Option<Kernels<i64>> {
    Some(match data_type {
        IrType::Int64 => native!(Int64),
        IrType::UInt64 => reinterpreted!(UInt64 => i64),
        IrType::Date64 => native!(Int64),
        IrType::Time64(TimeUnit::Microsecond) => native!(Int64),
        IrType::Time64(TimeUnit::Nanosecond) => native!(Int64),
        IrType::Timestamp(TimeUnit::Second, _) => native!(Int64),
        IrType::Timestamp(TimeUnit::Millisecond, _) => native!(Int64),
        IrType::Timestamp(TimeUnit::Microsecond, _) => native!(Int64),
        IrType::Timestamp(TimeUnit::Nanosecond, _) => native!(Int64),
        IrType::Duration(TimeUnit::Second) => native!(Int64),
        IrType::Duration(TimeUnit::Millisecond) => native!(Int64),
        IrType::Duration(TimeUnit::Microsecond) => native!(Int64),
        IrType::Duration(TimeUnit::Nanosecond) => native!(Int64),
        IrType::Decimal32(_, _) => converted!(Int32 => i64, |v| v as i64),
        IrType::Decimal64(_, _) => native!(Int64),
        IrType::Decimal128(_, _) => converted!(Int128 => i64, |v| v as i64),
        IrType::Decimal256(_, _) => {
            converted!(Int256 => i64, |v| v.low as i64)
        }
        _ => return None,
    })
}

/// The encoder of the column `descr`, with the fallback encoding of the
/// properties.
#[inline(never)]
fn encoder<P: PhysicalValue>(
    kernels: Kernels<P>,
    unsigned: bool,
    is_float: bool,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> Option<Box<dyn ValueEncoder>> {
    let fallback = new_fallback(P::WIDTH, is_float, descr, props)?;
    let policy = AbandonPolicy::of(descr, props);
    let path = descr.path();
    let encoder =
        PrimitiveCodec::new_encoder(kernels, unsigned, is_float, fallback, policy, path, props);
    Some(Box::new(encoder))
}

/// Whether `data_type` (or a dictionary of it) can be encoded into `descr`
/// under `props` as a primitive column, without allocating encoder state.
pub(crate) fn is_supported(
    data_type: &IrType,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> bool {
    let (data_type, _) = keyed_values(data_type);
    match (descr.physical_type(), data_type) {
        (PhysicalType::INT32, _) => {
            int32_kernels(data_type).is_some() && fallback_supported(false, descr, props)
        }
        (PhysicalType::INT64, _) => {
            int64_kernels(data_type).is_some() && fallback_supported(false, descr, props)
        }
        (PhysicalType::FLOAT, IrType::Float32) | (PhysicalType::DOUBLE, IrType::Float64) => {
            fallback_supported(true, descr, props)
        }
        _ => false,
    }
}

/// The encoder for `data_type`, or a dictionary of it, stored in the column
/// `descr`, or `None` if
/// this writer cannot encode that combination yet.
pub(crate) fn try_new(
    data_type: &IrType,
    descr: &ColumnDescriptor,
    props: &WriteOptions,
) -> Option<Box<dyn ValueEncoder>> {
    let (data_type, _) = keyed_values(data_type);
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED;

    match (descr.physical_type(), data_type) {
        (PhysicalType::INT32, _) => {
            encoder(int32_kernels(data_type)?, unsigned, false, descr, props)
        }
        (PhysicalType::INT64, _) => {
            let kernels = int64_kernels(data_type)?;
            encoder(kernels, unsigned, false, descr, props)
        }
        (PhysicalType::FLOAT, IrType::Float32) => {
            encoder(reinterpreted!(Float32 => i32), false, true, descr, props)
        }
        (PhysicalType::DOUBLE, IrType::Float64) => {
            encoder(reinterpreted!(Float64 => i64), false, true, descr, props)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::values::{Decision, Step};
    use super::*;
    use rand::prelude::*;

    /// Steps through `values`, checking the keys, and returns whether the
    /// dictionary ended up hashed.
    fn intern(e: &mut PrimitiveEncoder<i64>, values: &[i64]) -> bool {
        let array = LeafColumnData::new(
            crate::leaf::LeafPayload::Flat(crate::leaf::FlatLeafValues::Fixed {
                width: 8,
                data: par1_ir::buffer::IrBuf::from_vec(values.to_vec()).into_raw(),
            }),
            0,
            values.len(),
            None,
        );
        let mut offset = 0;
        while offset < values.len() {
            match e
                .step(&array, offset, values.len() - offset, false)
                .unwrap()
            {
                Step::Took { rows, .. } => offset += rows,
                Step::Check => assert_eq!(e.check(), Decision::Keep),
                Step::FlushPage => unreachable!("pages hold 20,000 rows"),
            }
        }

        let dict = e.dict_mut();
        assert_eq!(dict.keys.len(), values.len());

        for (k, v) in dict.keys.iter().zip(values) {
            assert_eq!(dict.values.value(*k), *v as u64);
        }

        dict.encode_keys(&mut Vec::new()).unwrap();
        let hashed = dict.values.is_hashed();
        e.observer_mut().clear_page();
        hashed
    }

    #[test]
    fn strategies_follow_the_value_range() {
        let props = WriteOptions::default();
        let path = ColumnPath::from("c");
        let mut e = PrimitiveCodec::new_encoder(
            native!(Int64),
            false,
            false,
            Fallback::Plain,
            AbandonPolicy::Standard,
            &path,
            &props,
        );
        let mut rng = StdRng::seed_from_u64(2);
        let dense: Vec<i64> = (0..10_000).map(|_| rng.random_range(-500..500)).collect();
        assert!(!intern(&mut e, &dense));

        // The direct table grows with the range, up to its limit
        let wider: Vec<i64> = (0..10_000).map(|_| rng.random_range(0..100_000)).collect();
        assert!(!intern(&mut e, &wider));
        let far: Vec<i64> = (0..5000).map(|i| (1 << 40) | (i % 100)).collect();
        assert!(intern(&mut e, &far));
        e.reset();
        assert!(!intern(&mut e, &dense));
        e.reset();
        let pool: Vec<i64> = (0..500).map(|_| rng.random::<i64>() >> 3 << 3).collect();
        let sparse: Vec<i64> = (0..10_000)
            .map(|_| pool[rng.random_range(0..pool.len())])
            .collect();
        assert!(intern(&mut e, &sparse));
    }
}
