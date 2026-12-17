//! Value-decoding contracts ([`ValueDecoder`]), encoding families ([`fixed`],
//! [`bytes`], [`dict`]), page-local selection extents ([`extent`]), dictionary
//! filter contracts ([`dict_filter`]), and `(PhysicalType, IrType)` decoder
//! construction ([`factory`]) shared by [`crate::leaf`] and [`crate::nested`].

pub(crate) mod bytes;
pub(crate) mod dict;
pub(crate) mod dict_filter;
pub(crate) mod dict_scan;
pub(crate) mod extent;
pub(crate) mod factory;
pub(crate) mod fixed;
mod validity;

pub use crate::settings::Utf8Mode;
pub(crate) use extent::{BufMode, PageCtl};
pub(crate) use factory::{
    ChunkMeta, ChunkOptions, DEFAULT_MAX_ROW_BYTES, PlainFixedKind, build_decoder, open_pages,
    open_sparse_pages,
};
use validity::selected_word_mask;
pub(crate) use validity::{LazyValidity, Slots};

use std::any::Any;
use std::marker::PhantomData;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::WordMask;
use par1_ir::buffer::ColumnPool;
use par1_ir::{BitBuilder, BitSlice, IrColumn, Validity};
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::byte_stream_split::{ByteStreamSplitDecoder, ByteStreamSplitState};
use par1_kernel::delta::{
    DeltaBitPackDecoder, DeltaBitPackState, DeltaByteArrayDecoder, DeltaByteArrayState,
    DeltaLengthDecoder, DeltaLengthState, DeltaValue,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, HybridState, RleBoolDecoder, RleBoolState};

use crate::page::{DataHeader, DecompressingPage, DictionaryHeader, Page, PageBuffer, Pages};
use crate::selection::{MaskSlice, for_each_nullable_chunk};
use dict_filter::{DictFilterState, DictSelectCtl};
use dict_scan::{DictMatchCtl, match_dict_extent};
use extent::PageExtent;

/// Partially or fully decompressed dictionary page retained across batches
/// after a sparse dictionary resolution so subsequent batches (or a transition
/// to full dictionary decoding) finish or reuse it without decompressing the
/// dictionary page a second time.
pub(crate) enum SparseDictCursor {
    Stream(Box<DecompressingPage>),
    Full(PageBuffer),
}

impl SparseDictCursor {
    /// Opens a dictionary page for sparse resolution, choosing streaming
    /// decompression when `pages` supports it and `max_key` ends meaningfully
    /// before `dict_len` (`< 15/16` above 256 KiB uncompressed, `< 7/8`
    /// otherwise). When streaming does not require full verification and
    /// `prefill_bytes` is `Some(need)`, advances the stream to at least `need`
    /// bytes immediately.
    pub(super) fn open(
        pages: &mut Pages,
        dict_header: &DictionaryHeader,
        max_key: usize,
        dict_len: usize,
        prefill_bytes: Option<usize>,
    ) -> Result<Self> {
        let uncomp = dict_header.body.uncompressed_size();
        let want_stream = pages.supports_streaming(&dict_header.body)
            && if uncomp > (256 << 10) {
                max_key.saturating_add(1).saturating_mul(16) < dict_len.saturating_mul(15)
            } else {
                max_key.saturating_add(1).saturating_mul(8) < dict_len.saturating_mul(7)
            };
        if want_stream && let Some(mut dp) = pages.begin_decompress(&dict_header.body)? {
            if dp.must_finish() {
                dp.finish()?;
            } else if let Some(need) = prefill_bytes {
                dp.fill_to(need)?;
            }
            Ok(Self::Stream(Box::new(dp)))
        } else {
            Ok(Self::Full(pages.body(&dict_header.body)?))
        }
    }

    /// Stores this cursor in `cursor_out` when retained for later batches
    /// (promoting completed streaming decoders to [`Self::Full`]), or drops it
    /// immediately to release transient buffers.
    #[inline(never)]
    pub(super) fn finalize(self, cursor_out: Option<&mut Option<Self>>) -> Result<()> {
        if let Some(slot) = cursor_out {
            *slot = Some(match self {
                Self::Full(b) => Self::Full(b),
                Self::Stream(dp) if dp.is_done() => Self::Full(dp.into_page_buffer()?),
                Self::Stream(dp) => Self::Stream(dp),
            });
        }
        Ok(())
    }
}

/// Validates that an optional batch validity bitmap matches the decoder's
/// internally accumulated row length `len`.
#[inline]
pub(super) fn check_nulls_len(len: usize, nulls: Option<&Validity>) -> Result<()> {
    if let Some(v) = nulls
        && v.len() != len
    {
        return Err(ParquetError::general_fmt(format_args!(
            "validity bitmap length {} does not match decoded batch length {len}",
            v.len()
        )));
    }
    Ok(())
}

/// Minimum dictionary entry count to consider deferred sparse dictionary
/// resolution on selective reads (tiny dictionaries are cheap to decode whole).
pub(crate) const SPARSE_DICT_MIN_ENTRIES: usize = 256;

/// Accumulator for surviving dictionary indices and slot validity collected
/// across sparse selective runs/pages before resolving the dictionary once per
/// batch.
#[derive(Default)]
pub(crate) struct PendingSparseDict {
    /// Non-null dictionary keys staged in slot order; `keys.len()` must match
    /// the exact number of valid slots recorded in `validity` when flushed.
    pub(crate) keys: Vec<u32>,
    validity: LazyValidity,
}

impl PendingSparseDict {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.validity.len()
    }

    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.validity.clear_reuse();
    }

    #[inline]
    pub(crate) fn push_valid(&mut self, count: usize) {
        self.validity.push_valid_n(count);
    }

    #[inline]
    pub(crate) fn push_nulls(&mut self, count: usize) {
        self.validity.push_null_n(count, 0);
    }

    #[inline]
    pub(crate) fn push_mask(&mut self, mask: BitSlice<'_>) {
        self.validity.append_mask(mask, 0);
    }

    pub(crate) fn flush(
        &mut self,
        family: &mut dyn DynValueDecoder,
        pages: &mut Pages,
        dictionary: &mut Dictionary,
        batch: &mut Batch,
        prefer_cached: bool,
        retain_cursor: bool,
    ) -> Result<()> {
        let slots = self.validity.len();
        if slots == 0 {
            return Ok(());
        }
        if self.keys.is_empty() {
            debug_assert_eq!(
                self.validity
                    .as_mixed_mask()
                    .map_or(slots, |mask| mask.valid_count()),
                0,
                "PendingSparseDict flushed empty keys with valid slots recorded"
            );
            family.nulls(slots)?;
            batch.null(slots);
        } else {
            let use_cached = match dictionary.sparse_header() {
                None => true,
                Some((header, sparse_resolved)) => {
                    sparse_resolved
                        || prefer_cached
                        || self.keys.len().saturating_mul(8) > header.num_values as usize
                }
            };
            let slots_val = self.validity.as_mixed_mask();
            match slots_val {
                None => assert_eq!(
                    self.keys.len(),
                    slots,
                    "PendingSparseDict key count ({}) disagrees with all-valid slot count ({slots})",
                    self.keys.len()
                ),
                Some(mask) => {
                    assert_eq!(
                        self.keys.len(),
                        mask.valid_count(),
                        "PendingSparseDict key count ({}) disagrees with mixed valid slot count ({})",
                        self.keys.len(),
                        mask.valid_count()
                    );
                }
            }
            assert!(
                family.supports_sparse_dict(),
                "PendingSparseDict flushed against decoder without sparse dict support"
            );
            if use_cached {
                family
                    .gather_sparse_dict_cached(pages, dictionary, &self.keys, slots, slots_val)?;
            } else {
                let dict_hdr = dictionary.header().ok_or_else(|| {
                    ParquetError::general(
                        "sparse dictionary flush without pending dictionary header",
                    )
                })?;
                let mut cursor_slot = None;
                let cursor_out = retain_cursor.then_some(&mut cursor_slot);
                family.resolve_sparse_dict(
                    pages, dict_hdr, &self.keys, slots, slots_val, cursor_out,
                )?;
                dictionary.record_sparse_resolution(cursor_slot);
            }
            match slots_val {
                None => batch.valid(slots),
                Some(mask) => batch.mask(mask),
            }
        }
        self.clear();
        Ok(())
    }
}

/// Callback executed inside [`DecoderState::with_bound`] with an owned live
/// decoder bound to a single page slice lifetime `'a`, returning both the
/// advanced decoder (to commit back) and the call's output.
pub(crate) trait BindOp<S: DecoderState + ?Sized> {
    type Output;

    fn call(self, bound: S::Bound<'_>) -> (S::Bound<'_>, Self::Output);
}

/// Lifetime-free per-page decoder state bound once per batch or extent to its
/// page values slice `&[u8]`.
///
/// Inner loops operate directly on borrowed `'a` decoders in registers, then
/// commit the updated cursor back into `self` once the batch/extent finishes.
pub(crate) trait DecoderState: Send + 'static {
    type Bound<'a>;

    /// Binds an owned live decoder to `section`, runs `op`, and commits the
    /// updated cursor back into `self`.
    fn with_bound<O: BindOp<Self>>(&mut self, section: &[u8], op: O) -> O::Output;

    /// Shared access to dictionary index state when this decoder holds
    /// dictionary indices.
    #[inline(always)]
    fn dictionary_indices_ref(&self) -> Option<&HybridState> {
        None
    }

    /// Mutable access to dictionary index state when this decoder holds
    /// dictionary indices.
    #[inline(always)]
    fn dictionary_indices_mut(&mut self) -> Option<&mut HybridState> {
        None
    }
}

impl DecoderState for () {
    type Bound<'a> = ();

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, _section: &[u8], op: O) -> O::Output {
        op.call(()).1
    }
}

/// Lifetime-free per-page values state stored inside [`ErasedValues`].
pub(crate) enum ValuesState<E, X> {
    /// PLAIN values from byte `pos` (or bit `pos` for booleans) of the page's
    /// values section.
    Plain { pos: usize },
    /// The decoder's other encoding: dictionary indices ([`IndicesState`]), or
    /// `RLE` for booleans ([`RleBoolState`]).
    Encoded(E),
    /// `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`,
    /// or `BYTE_STREAM_SPLIT`.
    Other(X),
}

impl<E: DecoderState, X: DecoderState> ValuesState<E, X> {
    /// Binds a live borrowed [`Values`] over `section` once for `f`, writing
    /// the updated cursor back into `self` on return.
    #[inline(always)]
    pub(crate) fn with_bound<R>(
        &mut self,
        section: &[u8],
        f: impl for<'a> FnOnce(&mut Values<'a, E::Bound<'a>, X::Bound<'a>>) -> R,
    ) -> R {
        struct EncodedOp<F, X>(F, PhantomData<fn() -> X>);
        impl<E, X, F, R> BindOp<E> for EncodedOp<F, X>
        where
            E: DecoderState,
            X: DecoderState,
            F: for<'a> FnOnce(&mut Values<'a, E::Bound<'a>, X::Bound<'a>>) -> R,
        {
            type Output = R;

            #[inline(always)]
            fn call(self, enc: E::Bound<'_>) -> (E::Bound<'_>, R) {
                let mut v = Values::Encoded(enc);
                let res = (self.0)(&mut v);
                let Values::Encoded(enc) = v else {
                    unreachable!("ValueDecoder preserves Values::Encoded variant");
                };
                (enc, res)
            }
        }

        struct OtherOp<F, E>(F, PhantomData<fn() -> E>);
        impl<E, X, F, R> BindOp<X> for OtherOp<F, E>
        where
            E: DecoderState,
            X: DecoderState,
            F: for<'a> FnOnce(&mut Values<'a, E::Bound<'a>, X::Bound<'a>>) -> R,
        {
            type Output = R;

            #[inline(always)]
            fn call(self, other: X::Bound<'_>) -> (X::Bound<'_>, R) {
                let mut v = Values::Other(other);
                let res = (self.0)(&mut v);
                let Values::Other(other) = v else {
                    unreachable!("ValueDecoder preserves Values::Other variant");
                };
                (other, res)
            }
        }

        match self {
            Self::Plain { pos } => {
                let mut v = Values::Plain {
                    data: section,
                    pos: *pos,
                };
                let res = f(&mut v);
                if let Values::Plain { pos: new_pos, .. } = v {
                    *pos = new_pos;
                }
                res
            }
            Self::Encoded(e) => e.with_bound(section, EncodedOp::<_, X>(f, PhantomData)),
            Self::Other(x) => x.with_bound(section, OtherOp::<_, E>(f, PhantomData)),
        }
    }

    #[inline(always)]
    pub(crate) fn dictionary_indices_ref(&self) -> Option<&HybridState> {
        match self {
            Self::Encoded(e) => e.dictionary_indices_ref(),
            Self::Plain { .. } | Self::Other(_) => None,
        }
    }

    #[inline(always)]
    pub(crate) fn dictionary_indices_mut(&mut self) -> Option<&mut HybridState> {
        match self {
            Self::Encoded(e) => e.dictionary_indices_mut(),
            Self::Plain { .. } | Self::Other(_) => None,
        }
    }
}

/// Borrowed [`Values`] view bound to a page's value section for decoder `F`.
pub(crate) type BoundValues<'a, F> = Values<
    'a,
    <<F as ValueDecoder>::Encoded as DecoderState>::Bound<'a>,
    <<F as ValueDecoder>::Other as DecoderState>::Bound<'a>,
>;

/// The values section of a data page, with the position of the next value:
/// PLAIN, in the dictionary (or boolean `RLE`) encoding of its
/// [`ValueDecoder`], which `E` decodes, or in a DELTA encoding or
/// BYTE_STREAM_SPLIT, which `X` decodes.
///
/// Each method of a value decoder matches on it once per call, never per
/// value.
pub(crate) enum Values<'a, E, X> {
    /// PLAIN values from byte `pos` of `data` (from bit `pos` for booleans).
    Plain { data: &'a [u8], pos: usize },
    /// The decoder's other encoding: dictionary indices ([`Indices`]), or
    /// `RLE` for booleans.
    Encoded(E),
    /// `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`
    /// or `BYTE_STREAM_SPLIT`, those of them the physical type allows.
    Other(X),
}

/// The decoder of the other encodings of a value decoder that has none: no
/// value of it is ever made.
pub(crate) enum Never {}

impl Never {
    /// Any type, from the value that does not exist.
    pub(crate) fn absurd<T>(&self) -> T {
        #[expect(
            clippy::uninhabited_references,
            reason = "a reference to a `Never` is never made either"
        )]
        match *self {}
    }
}

impl DecoderState for Never {
    type Bound<'a> = Never;

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, _section: &[u8], _op: O) -> O::Output {
        self.absurd()
    }
}

impl DecoderState for RleBoolState {
    type Bound<'a> = RleBoolDecoder<'a>;

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, section: &[u8], op: O) -> O::Output {
        let bound = self.bind(section);
        let (bound, res) = op.call(bound);
        self.commit(bound);
        res
    }
}

/// Lifetime-free state for [`IntValues`].
pub(crate) enum IntValuesState<T: DeltaValue> {
    Delta(DeltaBitPackState<T>),
    Split(ByteStreamSplitState),
}

impl<T: DeltaValue> IntValuesState<T> {
    pub(crate) fn new(encoding: Encoding, section: &[u8]) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_BINARY_PACKED => {
                Some(DeltaBitPackState::try_new(section).map(Self::Delta))
            }
            Encoding::BYTE_STREAM_SPLIT => {
                Some(ByteStreamSplitState::try_new(section, size_of::<T>()).map(Self::Split))
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn bind<'a>(&self, section: &'a [u8]) -> IntValues<'a, T> {
        match self {
            Self::Delta(s) => IntValues::Delta(s.bind(section)),
            Self::Split(s) => IntValues::Split(s.bind(section)),
        }
    }

    #[inline(always)]
    pub(crate) fn commit(&mut self, bound: IntValues<'_, T>) {
        match (self, bound) {
            (Self::Delta(s), IntValues::Delta(d)) => s.commit(d),
            (Self::Split(s), IntValues::Split(d)) => s.commit(d),
            _ => unreachable!("IntValues variant matches IntValuesState"),
        }
    }
}

/// An `INT32` (`T` = `i32`) or `INT64` (`i64`) values section in
/// `DELTA_BINARY_PACKED` or `BYTE_STREAM_SPLIT`.
pub(crate) enum IntValues<'a, T: DeltaValue> {
    Delta(DeltaBitPackDecoder<'a, T>),
    Split(ByteStreamSplitDecoder<'a>),
}

impl<T: DeltaValue> IntValues<'_, T> {
    pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Delta(d) => d.skip(n),
            Self::Split(d) => d.skip(n),
        }
    }
}

/// Lifetime-free state for [`FlbaValues`].
#[expect(
    clippy::large_enum_variant,
    reason = "one per data page, which holds it once: its size does not matter"
)]
pub(crate) enum FlbaValuesState {
    Bytes(DeltaByteArrayState),
    Split(ByteStreamSplitState),
}

impl FlbaValuesState {
    pub(crate) fn new(encoding: Encoding, section: &[u8], width: usize) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_BYTE_ARRAY => {
                Some(DeltaByteArrayState::try_new(section).map(Self::Bytes))
            }
            Encoding::BYTE_STREAM_SPLIT => {
                Some(ByteStreamSplitState::try_new(section, width).map(Self::Split))
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn bind<'a>(&mut self, section: &'a [u8]) -> FlbaValues<'a> {
        match self {
            Self::Bytes(s) => FlbaValues::Bytes(s.bind(section)),
            Self::Split(s) => FlbaValues::Split(s.bind(section)),
        }
    }

    #[inline(always)]
    pub(crate) fn commit(&mut self, bound: FlbaValues<'_>) {
        match (self, bound) {
            (Self::Bytes(s), FlbaValues::Bytes(d)) => s.commit(d),
            (Self::Split(s), FlbaValues::Split(d)) => s.commit(d),
            _ => unreachable!("FlbaValues variant matches FlbaValuesState"),
        }
    }
}

impl DecoderState for FlbaValuesState {
    type Bound<'a> = FlbaValues<'a>;

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, section: &[u8], op: O) -> O::Output {
        let bound = self.bind(section);
        let (bound, res) = op.call(bound);
        self.commit(bound);
        res
    }
}

/// A `FIXED_LEN_BYTE_ARRAY` values section in `DELTA_BYTE_ARRAY` or
/// `BYTE_STREAM_SPLIT`.
#[expect(
    clippy::large_enum_variant,
    reason = "one per data page, which holds it once: its size does not matter"
)]
pub(crate) enum FlbaValues<'a> {
    Bytes(DeltaByteArrayDecoder<'a>),
    Split(ByteStreamSplitDecoder<'a>),
}

impl FlbaValues<'_> {
    /// Appends the bytes of the next `n` values, of `width` bytes (that of
    /// [`FlbaValuesState::new`]), to `out`: those of PLAIN values.
    pub(crate) fn decode_fixed(&mut self, n: usize, width: usize, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Bytes(d) => d.decode_fixed(n, width, out),
            Self::Split(d) => d.decode_fixed(n, out),
        }
    }

    pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Bytes(d) => d.skip(n),
            Self::Split(d) => d.skip(n),
        }
    }
}

/// Lifetime-free state for [`ByteValues`].
pub(crate) enum ByteValuesState {
    Length(DeltaLengthState),
    Bytes(DeltaByteArrayState),
}

impl ByteValuesState {
    pub(crate) fn new(encoding: Encoding, section: &[u8]) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_LENGTH_BYTE_ARRAY => {
                Some(DeltaLengthState::try_new(section).map(Self::Length))
            }
            Encoding::DELTA_BYTE_ARRAY => {
                Some(DeltaByteArrayState::try_new(section).map(Self::Bytes))
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn bind<'a>(&mut self, section: &'a [u8]) -> ByteValues<'a> {
        match self {
            Self::Length(s) => ByteValues::Length(s.bind(section)),
            Self::Bytes(s) => ByteValues::Bytes(s.bind(section)),
        }
    }

    #[inline(always)]
    pub(crate) fn commit(&mut self, bound: ByteValues<'_>) {
        match (self, bound) {
            (Self::Length(s), ByteValues::Length(d)) => s.commit(d),
            (Self::Bytes(s), ByteValues::Bytes(d)) => s.commit(d),
            _ => unreachable!("ByteValues variant matches ByteValuesState"),
        }
    }
}

impl DecoderState for ByteValuesState {
    type Bound<'a> = ByteValues<'a>;

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, section: &[u8], op: O) -> O::Output {
        let bound = self.bind(section);
        let (bound, res) = op.call(bound);
        self.commit(bound);
        res
    }
}

/// A `BYTE_ARRAY` values section in `DELTA_LENGTH_BYTE_ARRAY` or
/// `DELTA_BYTE_ARRAY`.
#[derive(Clone)]
pub(crate) enum ByteValues<'a> {
    Length(DeltaLengthDecoder<'a>),
    Bytes(DeltaByteArrayDecoder<'a>),
}

impl ByteValues<'_> {
    pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Length(d) => d.skip(n),
            Self::Bytes(d) => d.skip(n),
        }
    }
}

/// The PLAIN bytes of `data` from `pos` on.
pub(crate) fn rest(data: &[u8], pos: usize) -> &[u8] {
    data.get(pos..).unwrap_or_default()
}

/// Reserves room for `n` more values, or an error.
#[inline]
pub(crate) fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.try_reserve(n).map_err(|e| reserve_err(n, e))
}

#[cold]
#[inline(never)]
fn reserve_err(n: usize, e: std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!("cannot allocate {n} values: {e}"))
}

#[cold]
#[inline(never)]
fn panic_type_mismatch(what: &'static str) -> ! {
    panic!("{what}")
}

/// The encoding of `code`, or an error if the Parquet format defines no
/// encoding of that code.
pub(crate) fn known(code: EncodingCode) -> Result<Encoding> {
    code.known().ok_or_else(|| {
        ParquetError::general_fmt(format_args!(
            "encoding {} is not one the Parquet format defines",
            code.code()
        ))
    })
}

/// The error of the values of a data page in `encoding`, which the decoder
/// of the column does not support: invalid if the format does not allow it
/// for the physical type of the column (`RLE` is only for booleans, which
/// accept it, `BIT_PACKED` only for levels, and the DELTA encodings and
/// BYTE_STREAM_SPLIT for the types whose decoders handle them), not
/// implemented otherwise.
#[cold]
#[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
fn not_decoded(encoding: Encoding) -> ParquetError {
    match encoding {
        Encoding::RLE
        | Encoding::BIT_PACKED
        | Encoding::DELTA_BINARY_PACKED
        | Encoding::DELTA_LENGTH_BYTE_ARRAY
        | Encoding::DELTA_BYTE_ARRAY
        | Encoding::BYTE_STREAM_SPLIT => ParquetError::general_fmt(format_args!(
            "{encoding} is not a valid encoding of the values of this column's physical type"
        )),
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => ParquetError::nyi_fmt(
            format_args!("Decoding {encoding} pages of this column type is not implemented yet"),
        ),
        e => ParquetError::nyi_fmt(format_args!("Decoding {e} pages is not implemented yet")),
    }
}

/// Borrowed dictionary indices and shared dictionary reference bound for a
/// single decode/skip/select call.
pub(crate) struct Indices<'a, D> {
    pub(crate) indices: HybridDecoder<'a>,
    pub(crate) dict: &'a D,
}

/// Lifetime-free dictionary index cursor paired with its shared dictionary.
pub(crate) struct IndicesState<D> {
    pub(crate) indices: HybridState,
    pub(crate) dict: Arc<D>,
}

impl<D: Send + Sync + 'static> DecoderState for IndicesState<D> {
    type Bound<'a> = Indices<'a, D>;

    #[inline(always)]
    fn with_bound<O: BindOp<Self>>(&mut self, section: &[u8], op: O) -> O::Output {
        let dict: &D = &self.dict;
        let bound = Indices {
            indices: self.indices.bind(section),
            dict,
        };
        let (bound, res) = op.call(bound);
        let Indices { indices, .. } = bound;
        self.indices.commit(indices);
        res
    }

    #[inline(always)]
    fn dictionary_indices_ref(&self) -> Option<&HybridState> {
        Some(&self.indices)
    }

    #[inline(always)]
    fn dictionary_indices_mut(&mut self) -> Option<&mut HybridState> {
        Some(&mut self.indices)
    }
}

/// Mutually exclusive lifecycle state for a column chunk's dictionary page.
enum DictState {
    Absent,
    Pending {
        header: DictionaryHeader,
        /// Resumable partially or fully decompressed dictionary page retained
        /// after an earlier sparse resolution when more rows remain.
        cursor: Option<SparseDictCursor>,
        /// Set once a non-empty sparse resolution has decompressed the page so
        /// a subsequent batch materializes and caches the decoded dictionary.
        sparse_resolved: bool,
        /// Set once dictionary mask caching is permanently disabled for this
        /// chunk (budget exceeded, overflow, or lossy entries).
        filter_disabled: bool,
    },
    Filtering {
        header: DictionaryHeader,
        cursor: Option<SparseDictCursor>,
        sparse_resolved: bool,
        state: DictFilterState,
    },
    Decoded {
        header: DictionaryHeader,
        value: ErasedDict,
        filter: Option<DictFilterState>,
        filter_disabled: bool,
    },
}

/// The dictionary page of a chunk: its header until a dictionary-encoded
/// data page is loaded, then its entries, shared by the pages that use it.
pub(crate) struct Dictionary {
    state: DictState,
}

impl Dictionary {
    /// The dictionary of a chunk before its first page.
    pub(crate) fn new() -> Self {
        Self {
            state: DictState::Absent,
        }
    }

    /// Keeps the dictionary page `header` for later.
    pub(crate) fn keep(&mut self, header: DictionaryHeader) {
        self.state = DictState::Pending {
            header,
            cursor: None,
            sparse_resolved: false,
            filter_disabled: false,
        };
    }

    /// Returns `(header, sparse_resolved)` only while the dictionary page is
    /// still neither decoded nor opened for dictionary predicate caching.
    pub(crate) fn pending_unfiltered(&self) -> Option<(&DictionaryHeader, bool)> {
        match &self.state {
            DictState::Pending {
                header,
                sparse_resolved,
                ..
            } => Some((header, *sparse_resolved)),
            DictState::Absent | DictState::Filtering { .. } | DictState::Decoded { .. } => None,
        }
    }

    /// Returns the dictionary entry count when this chunk's pending unfiltered
    /// `PLAIN` dictionary page qualifies for deferred sparse resolution on a
    /// selective window (`window_selected` surviving rows out of `window_rows`,
    /// with `initial_rows_left` rows remaining in the chunk at window start).
    pub(crate) fn sparse_dict_len(
        &self,
        window_selected: usize,
        window_rows: usize,
        initial_rows_left: u64,
    ) -> Option<usize> {
        let (dict_hdr, sparse_resolved) = self.pending_unfiltered()?;
        if !matches!(
            known(dict_hdr.encoding).ok()?,
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
        ) {
            return None;
        }
        let dict_len = dict_hdr.num_values as usize;
        if dict_len < SPARSE_DICT_MIN_ENTRIES {
            return None;
        }
        if window_selected == 0 {
            return Some(dict_len);
        }
        if sparse_resolved {
            return None;
        }
        let rows_left = usize::try_from(initial_rows_left).unwrap_or(usize::MAX);
        let est_rg_selected = if window_rows > 0 && rows_left > window_rows {
            window_selected.saturating_mul(rows_left.div_ceil(window_rows))
        } else {
            window_selected
        };
        (est_rg_selected.saturating_mul(8) <= dict_len).then_some(dict_len)
    }

    fn sparse_header(&self) -> Option<(&DictionaryHeader, bool)> {
        match &self.state {
            DictState::Pending {
                header,
                sparse_resolved,
                ..
            }
            | DictState::Filtering {
                header,
                sparse_resolved,
                ..
            } => Some((header, *sparse_resolved)),
            DictState::Absent | DictState::Decoded { .. } => None,
        }
    }

    fn record_sparse_resolution(&mut self, new_cursor: Option<SparseDictCursor>) {
        if let DictState::Pending {
            cursor,
            sparse_resolved,
            ..
        }
        | DictState::Filtering {
            cursor,
            sparse_resolved,
            ..
        } = &mut self.state
        {
            if let Some(c) = new_cursor {
                *cursor = Some(c);
            }
            *sparse_resolved = true;
        }
    }

    /// Returns the dictionary page header once seen for this column chunk.
    pub(crate) fn header(&self) -> Option<&DictionaryHeader> {
        match &self.state {
            DictState::Absent => None,
            DictState::Pending { header, .. }
            | DictState::Filtering { header, .. }
            | DictState::Decoded { header, .. } => Some(header),
        }
    }

    /// Returns whether the decoded dictionary entries are already cached.
    pub(crate) fn is_decoded(&self) -> bool {
        matches!(self.state, DictState::Decoded { .. })
    }

    /// Returns whether dictionary mask caching has been disabled for this chunk.
    pub(crate) fn is_filter_disabled(&self) -> bool {
        matches!(
            self.state,
            DictState::Pending {
                filter_disabled: true,
                ..
            } | DictState::Decoded {
                filter_disabled: true,
                ..
            }
        )
    }

    /// Borrows the active dictionary filter cache state, if present.
    pub(crate) fn filter_state(&self) -> Option<&DictFilterState> {
        match &self.state {
            DictState::Filtering { state, .. } => Some(state),
            DictState::Decoded { filter, .. } => filter.as_ref(),
            DictState::Absent | DictState::Pending { .. } => None,
        }
    }

    /// Mutably borrows the active dictionary filter cache state, if present.
    pub(crate) fn filter_state_mut(&mut self) -> Option<&mut DictFilterState> {
        match &mut self.state {
            DictState::Filtering { state, .. } => Some(state),
            DictState::Decoded { filter, .. } => filter.as_mut(),
            DictState::Absent | DictState::Pending { .. } => None,
        }
    }

    /// Installs `new_state` after opening the dictionary for predicate caching.
    pub(crate) fn set_filter_state(&mut self, new_state: DictFilterState) {
        self.state = match std::mem::replace(&mut self.state, DictState::Absent) {
            DictState::Pending {
                header,
                cursor,
                sparse_resolved,
                ..
            }
            | DictState::Filtering {
                header,
                cursor,
                sparse_resolved,
                ..
            } => DictState::Filtering {
                header,
                cursor,
                sparse_resolved,
                state: new_state,
            },
            DictState::Decoded {
                header,
                value,
                filter_disabled,
                ..
            } => DictState::Decoded {
                header,
                value,
                filter: Some(new_state),
                filter_disabled,
            },
            DictState::Absent => unreachable!("filter state requires a dictionary header"),
        };
    }

    /// Drops any active dictionary filter cache state and, when `disable` is
    /// set, marks dictionary filtering permanently disabled for this chunk.
    pub(crate) fn clear_filter_state(&mut self, disable: bool) {
        self.state = match std::mem::replace(&mut self.state, DictState::Absent) {
            DictState::Absent => DictState::Absent,
            DictState::Pending {
                header,
                cursor,
                sparse_resolved,
                filter_disabled,
            } => DictState::Pending {
                header,
                cursor,
                sparse_resolved,
                filter_disabled: filter_disabled || disable,
            },
            DictState::Filtering {
                header,
                cursor,
                sparse_resolved,
                ..
            } => DictState::Pending {
                header,
                cursor,
                sparse_resolved,
                filter_disabled: disable,
            },
            DictState::Decoded {
                header,
                value,
                filter_disabled,
                ..
            } => DictState::Decoded {
                header,
                value,
                filter: None,
                filter_disabled: filter_disabled || disable,
            },
        };
    }
}

/// Opens lifetime-free page value state over `section` in `encoding` for
/// `decoder`: PLAIN, the decoder's other encoding (loading the chunk's
/// dictionary from `pages` if needed), or a DELTA / BYTE_STREAM_SPLIT encoding.
pub(crate) fn values_of<F: ValueDecoder>(
    decoder: &F,
    encoding: EncodingCode,
    section: &[u8],
    dictionary: &mut Dictionary,
    pages: &mut Pages,
) -> Result<ValuesState<F::Encoded, F::Other>> {
    match known(encoding)? {
        Encoding::PLAIN => Ok(ValuesState::Plain { pos: 0 }),
        e @ (Encoding::DELTA_BINARY_PACKED
        | Encoding::DELTA_LENGTH_BYTE_ARRAY
        | Encoding::DELTA_BYTE_ARRAY
        | Encoding::BYTE_STREAM_SPLIT) => match decoder.other(e, section) {
            Some(decoder) => Ok(ValuesState::Other(decoder?)),
            None => Err(not_decoded(e)),
        },
        e => {
            let dictionary = DictCtl { dictionary, pages };
            match decoder.encoded(e, section, dictionary) {
                Some(decoder) => Ok(ValuesState::Encoded(decoder?)),
                None => Err(not_decoded(e)),
            }
        }
    }
}

/// The header of the next data page of `pages`, keeping a dictionary page
/// before it in `dictionary` for later.
#[inline]
pub(crate) fn next_data_page(
    pages: &mut Pages,
    dictionary: &mut Dictionary,
) -> Result<Option<DataHeader>> {
    while let Some(page) = pages.next()? {
        match page {
            Page::Dictionary(header) => dictionary.keep(header),
            Page::Data(header) => return Ok(Some(header)),
        }
    }
    Ok(None)
}

/// Control handle for a chunk's dictionary, passed to a value decoder that
/// builds the decoder of a dictionary-encoded page: see [`Self::get`].
pub(crate) struct DictCtl<'c> {
    pub(crate) dictionary: &'c mut Dictionary,
    pub(crate) pages: &'c mut Pages,
}

type ErasedDict = Arc<dyn Any + Send + Sync>;
type DecodeDictFn<'f> = &'f mut dyn FnMut(&PageBuffer, usize) -> Result<ErasedDict>;

impl<'c> DictCtl<'c> {
    /// Creates a dictionary control handle borrowing `dictionary` and `pages`.
    pub(crate) fn new(dictionary: &'c mut Dictionary, pages: &'c mut Pages) -> Self {
        Self { dictionary, pages }
    }

    #[inline(never)]
    fn get_erased(self, decode: DecodeDictFn<'_>) -> Result<ErasedDict> {
        match &mut self.dictionary.state {
            DictState::Decoded { value, .. } => return Ok(Arc::clone(value)),
            DictState::Absent => {
                return Err(ParquetError::general(
                    "dictionary-encoded data page in a column chunk without a dictionary page"
                        .to_string(),
                ));
            }
            DictState::Filtering { state, .. } => {
                if let Some((body, len)) = state.take_body() {
                    let dict = decode(&body, len)?;
                    let DictState::Filtering { header, state, .. } =
                        std::mem::replace(&mut self.dictionary.state, DictState::Absent)
                    else {
                        unreachable!()
                    };
                    self.dictionary.state = DictState::Decoded {
                        header,
                        value: Arc::clone(&dict),
                        filter: Some(state),
                        filter_disabled: false,
                    };
                    // A dictionary that copied its entries out no longer needs the
                    // body, which dictionary filtering allocated outside the pool.
                    self.pages.recycle(body);
                    return Ok(dict);
                }
            }
            DictState::Pending { .. } => {}
        }
        // Keep the lightweight header slice inside `Decoded` (no extra heap
        // allocation) so a later dictionary filter can still open the
        // dictionary if needed, without pinning the decompressed body on
        // unfiltered or output-only chunks.
        let (len, body) = match &mut self.dictionary.state {
            DictState::Pending { header, cursor, .. }
            | DictState::Filtering { header, cursor, .. } => {
                match known(header.encoding)? {
                    Encoding::PLAIN | Encoding::PLAIN_DICTIONARY => {}
                    e => {
                        return Err(ParquetError::general_fmt(format_args!(
                            "dictionary page in {e}, not PLAIN"
                        )));
                    }
                }
                let body = match cursor.take() {
                    Some(SparseDictCursor::Full(buf)) => buf,
                    Some(SparseDictCursor::Stream(mut dp)) => {
                        if !dp.is_done() {
                            dp.finish()?;
                        }
                        dp.into_page_buffer()?
                    }
                    None => self.pages.body(&header.body)?,
                };
                (header.num_values as usize, body)
            }
            DictState::Absent | DictState::Decoded { .. } => unreachable!(),
        };
        let dict = decode(&body, len)?;
        self.dictionary.state =
            match std::mem::replace(&mut self.dictionary.state, DictState::Absent) {
                DictState::Pending {
                    header,
                    filter_disabled,
                    ..
                } => DictState::Decoded {
                    header,
                    value: Arc::clone(&dict),
                    filter: None,
                    filter_disabled,
                },
                DictState::Filtering { header, state, .. } => DictState::Decoded {
                    header,
                    value: Arc::clone(&dict),
                    filter: Some(state),
                    filter_disabled: false,
                },
                DictState::Absent | DictState::Decoded { .. } => unreachable!(),
            };
        Ok(dict)
    }

    /// The entries of the dictionary, decoded by `decode` from the PLAIN
    /// body of the dictionary page and its number of entries the first
    /// time; an error if the chunk has no dictionary page.
    pub(crate) fn get<D: Send + Sync + 'static>(
        self,
        decode: impl FnOnce(&PageBuffer, usize) -> Result<D>,
    ) -> Result<Arc<D>> {
        let mut decode = Some(decode);
        let dict = self.get_erased(&mut |body, len| {
            let f = decode
                .take()
                .unwrap_or_else(|| panic_type_mismatch("dictionary decoder called twice"));
            Ok(Arc::new(f(body, len)?))
        })?;
        Ok(dict
            .downcast::<D>()
            .unwrap_or_else(|_| panic_type_mismatch("dictionary type matches decoder")))
    }
}

#[inline(never)]
fn indices_erased(
    encoding: Encoding,
    section: &[u8],
    dictionary: DictCtl<'_>,
    decode: DecodeDictFn<'_>,
) -> Option<Result<(HybridState, ErasedDict)>> {
    match encoding {
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => Some(
            dictionary
                .get_erased(decode)
                .and_then(|dict| Ok((HybridState::dictionary_indices(section)?, dict))),
        ),
        _ => None,
    }
}

/// The [`ValueDecoder::encoded`] helper for dictionary-encoded pages: opens
/// lifetime-free [`IndicesState`] over `section` with the chunk's dictionary
/// decoded by `decode`; returns `None` for non-dictionary encodings.
pub(crate) fn indices<D: Send + Sync + 'static>(
    encoding: Encoding,
    section: &[u8],
    dictionary: DictCtl<'_>,
    decode: impl FnOnce(&PageBuffer, usize) -> Result<D>,
) -> Option<Result<IndicesState<D>>> {
    let mut decode = Some(decode);
    indices_erased(encoding, section, dictionary, &mut |body, len| {
        let f = decode
            .take()
            .unwrap_or_else(|| panic_type_mismatch("dictionary decoder called twice"));
        Ok(Arc::new(f(body, len)?))
    })
    .map(|res| {
        res.map(|(indices, dict)| IndicesState {
            indices,
            dict: dict
                .downcast::<D>()
                .unwrap_or_else(|_| panic_type_mismatch("dictionary type matches decoder")),
        })
    })
}

/// The entries of a dictionary that a read must not return: those that the
/// conversion to the target refuses (an `INTERVAL` that would lose a part).
/// A read of rows that select one fails with its error; a read whose rows
/// do not, or a skip, does not.
pub(crate) struct Lossy {
    /// Whether each entry is refused.
    refused: Vec<bool>,
    /// The error of a refused entry.
    error: Box<dyn Fn(usize) -> ParquetError + Send + Sync>,
}

impl Lossy {
    /// The entries `refused` of a dictionary, whose errors `error` makes;
    /// `None` if none is.
    pub(crate) fn new(
        refused: Vec<bool>,
        error: impl Fn(usize) -> ParquetError + Send + Sync + 'static,
    ) -> Option<Self> {
        refused.contains(&true).then(|| Self {
            refused,
            error: Box::new(error),
        })
    }

    /// Checks that no index of `indices` selects a refused entry: one
    /// reduction over them, and the error of the first that does.
    pub(crate) fn check(&self, indices: &[u32]) -> Result<()> {
        let refused = |&i: &u32| self.refused.get(i as usize).copied().unwrap_or(false);
        if !indices.iter().fold(false, |any, i| any | refused(i)) {
            return Ok(());
        }
        let first = indices.iter().find(|i| refused(i)).copied().unwrap_or(0);
        Err((self.error)(first as usize))
    }

    /// Checks the next `n` indices of `indices` as [`Self::check`] does,
    /// without consuming them, with `buf` for them.
    pub(crate) fn check_next(
        &self,
        indices: &HybridDecoder<'_>,
        n: usize,
        buf: &mut Vec<u32>,
    ) -> Result<()> {
        let mut ahead = indices.clone();
        buf.clear();
        ahead.decode_checked(n, u32::MAX, buf)?;
        self.check(buf)
    }
}

/// The validity of the batch being built, made only once a null comes.
#[derive(Default)]
pub(crate) struct Batch {
    validity: LazyValidity,
    pub(crate) capacity: usize,
}

impl Batch {
    #[inline]
    pub(crate) fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.validity.prepare_pool(pool);
    }

    #[inline]
    pub(crate) fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.validity.release_pool(pool);
    }

    /// The slots of the batch so far.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.validity.len()
    }

    #[inline]
    pub(crate) fn valid(&mut self, n: usize) {
        self.validity.push_valid_n(n);
    }

    #[inline]
    pub(crate) fn null(&mut self, n: usize) {
        self.validity.push_null_n(n, self.capacity);
    }

    /// Appends `width` validity bits packed in the low bits of `word`.
    #[inline]
    pub(crate) fn append_word(&mut self, word: u64, width: usize) {
        self.validity.append_word(word, width, self.capacity);
    }

    /// Appends the validity bits of `mask`, reusing its verified count when
    /// already tracked.
    #[inline]
    pub(crate) fn mask(&mut self, mask: BitSlice<'_>) {
        self.validity.append_mask(mask, self.capacity);
    }

    /// Reserves room for the validity of `n` more slots, if the batch has
    /// a validity yet, or an error.
    #[inline]
    pub(crate) fn reserve(&mut self, n: usize) -> Result<()> {
        self.validity.reserve_if_mixed(n)
    }

    #[inline]
    pub(crate) fn take_ir(&mut self) -> (usize, Option<Validity>) {
        self.validity.take_ir()
    }
}

/// The most rows a read reserves room for before decoding them.
pub(crate) const MAX_RESERVE: usize = 1 << 16;

/// Control block passed into [`ValueDecoder::select_page`], reusing caller
/// scratch buffers without heap allocations.
pub(crate) struct SelectCtl<'a, 'l> {
    pub(crate) nullable: bool,
    pub(crate) levels: &'a mut LevelDecoder<'l>,
    pub(crate) page: &'a PageCtl<'a>,
    pub(crate) sel: &'a MaskSlice<'a>,
    pub(crate) scratch: &'a mut BitBuilder,
    pub(crate) scratch_keys: &'a mut Vec<u32>,
    pub(crate) batch: &'a mut Batch,
}

/// Projected value-coordinate selection mask passed into
/// [`ValueDecoder::decode_masked`].
pub(crate) struct ValueMask<'a> {
    /// Packed selection bitmap over the encoded non-null values in the current
    /// block (`1` = decode, `0` = skip).
    pub(crate) vals: MaskSlice<'a>,
    /// Optional surviving-slot validity when some surviving slots are null
    /// (`slots.valid == vals.selected()`).
    pub(crate) slots: Option<Slots<'a>>,
}

impl ValueMask<'_> {
    /// Total output slots produced when every selected value in `self.vals` is
    /// accepted.
    #[inline]
    pub(super) fn out_slots(&self) -> usize {
        self.slots
            .as_ref()
            .map_or_else(|| self.vals.selected(), Slots::len)
    }
}

/// Control block passed into [`ValueDecoder::decode_masked`], bundling page
/// metadata and reusable caller scratch buffers.
pub(crate) struct DecodeCtl<'a> {
    pub(crate) page: &'a PageCtl<'a>,
    pub(crate) scratch_keys: &'a mut Vec<u32>,
    pub(crate) batch: &'a mut Batch,
}

/// Decoding of the values of a column of one physical type to one Arrow
/// type: the buffers of the batch being built, and how each encoding of a
/// page appends to them.
///
/// Every method appends to the batch's buffers and advances `values`; on an
/// error the reader is not used again, so neither needs restoring.
pub(crate) trait ValueDecoder: Send + 'static {
    /// The decoded dictionary page, for a decoder whose other encoding is
    /// the dictionary.
    type Dict: Send + Sync + 'static;
    /// Lifetime-free state for the decoder's encoding besides PLAIN.
    type Encoded: DecoderState;
    /// Lifetime-free state for the DELTA encodings and BYTE_STREAM_SPLIT that
    /// the physical type allows ([`Never`] for none).
    type Other: DecoderState;

    /// Opens lifetime-free state for `section` in `encoding` (not PLAIN), if
    /// that is the value decoder's other encoding; `dictionary` provides the
    /// chunk's dictionary to dictionary encodings.
    fn encoded(
        &self,
        encoding: Encoding,
        section: &[u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded>>;

    /// Opens lifetime-free state for `section` in `encoding` (a DELTA encoding
    /// or BYTE_STREAM_SPLIT), if the physical type allows it.
    fn other(&self, encoding: Encoding, section: &[u8]) -> Option<Result<Self::Other>>;

    /// The most rows a batch holds, at least 1.
    fn max_rows(&self) -> usize {
        usize::MAX
    }

    /// Reserves room for `rows` more slots, ahead of decoding them.
    fn reserve(&mut self, rows: usize) -> Result<()>;

    /// Appends `n` slots of the next `n` values; returns how many it took,
    /// fewer than `n` only if 32-bit offsets would overflow, the batch
    /// reached its cap on value bytes, or (for a flat leaf read as an
    /// Arrow dictionary) the batch holds slots of another kind of page,
    /// with exactly those values consumed.
    fn dense(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize>;

    /// Appends one slot per slot of `slots`, with the next value at a valid
    /// slot; returns how many slots it took, fewer than `slots.len` only as
    /// [`Self::dense`] does, with exactly their values consumed.
    fn spaced(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize>;

    /// Appends `n` null slots.
    fn nulls(&mut self, n: usize) -> Result<()>;

    /// Skips the next `n` values.
    fn skip(&mut self, values: &mut BoundValues<'_, Self>, n: usize) -> Result<()>;

    /// Leases optional reusable allocations for the next batch from `pool` and
    /// disables output shrink-to-fit until the batch finishes or
    /// [`Self::release_pool`] runs.
    fn prepare_pool(&mut self, _pool: &mut ColumnPool<'_>) {}

    /// Disables pooled mode and returns any untouched leased allocation to
    /// `pool`.
    fn release_pool(&mut self, _pool: &mut ColumnPool<'_>) {}

    /// Takes the accumulated batch slots, deriving row length from internal
    /// decoder storage and rejecting any mismatched `nulls` bitmap length.
    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn>;

    /// The `n` PLAIN values of `body` and entries that must not be returned.
    /// Returns `None` when the values cannot fit one column. The decoder
    /// holds no slot before or after this call.
    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        default_dictionary_column(self, body, n)
    }

    /// Whether [`Self::select_matching_dict_page`] supports fused single-pass
    /// dictionary predicate evaluation and surviving-value gather.
    fn supports_dict_select(&self) -> bool {
        false
    }

    /// Evaluates the cached dictionary predicate on the next `ctx.rows` rows
    /// of a dictionary-encoded `values` stream, appending the evaluation mask
    /// to `ctx.out_mask` and gathering only surviving values directly into
    /// `self` and `ctx.batch` in a single pass.
    ///
    /// Returns `Ok(true)` if handled, or `Ok(false)` with zero state modified
    /// if this decoder or page does not support fused dictionary selection.
    fn select_matching_dict_page(
        &mut self,
        _values: &mut BoundValues<'_, Self>,
        _ctl: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Whether [`Self::decode_masked`] accepts `values` for the page selection
    /// `sel`. Once this returns `true`, [`Self::decode_masked`] must not return
    /// [`MaskedStep::Fallback`] for sub-slices or projected value chunks of the
    /// same `values` stream.
    fn can_select_masked(&self, _values: &BoundValues<'_, Self>, _sel: &MaskSlice<'_>) -> bool {
        false
    }

    /// Encoding-specialized scattered selective decode for `ctl.sel.len()` rows
    /// of the current data page (`ctl.sel.len() <= ctl.page.rows_left`).
    ///
    /// Defaults to [`select_page_via_decode_masked`], which decodes definition
    /// levels in stack-resident 512-row chunks and feeds dense value-coordinate
    /// masks into [`Self::decode_masked`]. Decoders may override this only when
    /// fused row-level decoding avoids genuine overhead.
    ///
    /// When [`MaskedStep::Done`] is returned, `ctl.levels`, `values`,
    /// `ctl.batch`, and `self` have advanced by `consumed_rows` window rows
    /// (with only selected rows emitted into `self` and `ctl.batch`). When
    /// [`MaskedStep::Fallback`] is returned, zero state was modified.
    fn select_page(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        ctl: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        select_page_via_decode_masked(self, values, ctl)
    }

    /// Decodes only the non-null values selected by `mask.vals` (length equal
    /// to the total encoded values in the current block) directly in one pass,
    /// optionally spreading surviving values into `mask.slots` when some
    /// surviving slots are null (`slots.valid == mask.vals.selected()`).
    ///
    /// Returns [`MaskedStep::Done`] with the number of decoded values `taken`
    /// (`<= mask.vals.selected()`) when handled. When `taken < mask.vals.selected()`
    /// (byte-bounded early stop), `values` stops immediately before the
    /// `taken`-th selected value and only the prefix of slots strictly before
    /// it is emitted into `self` and `ctl.batch`. Returns
    /// [`MaskedStep::Fallback`] with no state modified to let the caller fall
    /// back to per-run decoding.
    fn decode_masked(
        &mut self,
        _values: &mut BoundValues<'_, Self>,
        _mask: &ValueMask<'_>,
        _ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        Ok(MaskedStep::Fallback)
    }

    /// Finishes a selective batch (e.g. compacting sparse byte-view buffers).
    fn finish_selected_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        self.finish_ir(nulls)
    }

    /// Whether this decoder supports resolving sparse dictionary keys directly
    /// from a raw `PLAIN` dictionary page without materializing `Self::Dict`.
    fn supports_sparse_dict(&self) -> bool {
        false
    }

    /// Resolves `keys` (valid dictionary indices for `slots` output slots)
    /// directly from `dict_header` without populating `Dictionary::decoded`.
    /// When `slots_validity` is `Some(mask)`, `mask` holds `slots` validity
    /// bits with `keys.len()` set bits; when `None`, all `slots == keys.len()`
    /// slots are valid.
    fn resolve_sparse_dict(
        &mut self,
        _pages: &mut Pages,
        _dict_header: &DictionaryHeader,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<BitSlice<'_>>,
        _cursor_out: Option<&mut Option<SparseDictCursor>>,
    ) -> Result<()> {
        unreachable!("resolve_sparse_dict called when supports_sparse_dict is false")
    }

    /// Materializes or reuses `dictionary.decoded` and gathers `keys` (valid
    /// dictionary indices for `slots` output slots) from the cached dictionary
    /// without re-decompressing the dictionary page on subsequent batches.
    fn gather_sparse_dict_cached(
        &mut self,
        _pages: &mut Pages,
        _dictionary: &mut Dictionary,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<BitSlice<'_>>,
    ) -> Result<()> {
        unreachable!("gather_sparse_dict_cached called when supports_sparse_dict is false")
    }

    /// The decoder as the one of byte arrays read as views, for the paths
    /// of a flat leaf that build views themselves.
    fn as_views(&mut self) -> Option<&mut bytes::Views> {
        None
    }
}

/// Default [`ValueDecoder::dictionary_column`] decoding `n` PLAIN values from
/// `body` via [`ValueDecoder::dense`] and [`ValueDecoder::finish_ir`].
pub(super) fn default_dictionary_column<D: ValueDecoder + ?Sized>(
    dec: &mut D,
    body: &PageBuffer,
    n: usize,
) -> Result<Option<(IrColumn, Option<Lossy>)>> {
    let mut values = Values::Plain {
        data: body.as_slice(),
        pos: 0,
    };
    let page = PageCtl::new(body, 0, u64::MAX, n, BufMode::Auto);
    let taken = dec.dense(&mut values, &page, n)?;
    if taken < n {
        // The bytes are not kept: they do not fit one array
        let _ = dec.finish_ir(None);
        return Ok(None);
    }
    Ok(Some((dec.finish_ir(None)?, None)))
}

/// Number of 64-bit row words packed per stack-resident nullable chunk in
/// [`select_page_via_decode_masked_with`] (512 rows).
const MASKED_CHUNK_WORDS: usize = 8;

/// Fixed-capacity stack bitmap accumulator for projecting nullable row masks
/// into dense value-space selection and surviving-slot validity bitmaps without
/// heap allocation.
struct StackBits<const N: usize> {
    words: [u64; N],
    len: usize,
}

impl<const N: usize> StackBits<N> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            words: [0; N],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, bits: u64, width: usize) {
        if width == 0 {
            return;
        }
        debug_assert!(width <= 64 && self.len + width <= N * 64);
        let word_idx = self.len / 64;
        let bit_idx = self.len % 64;
        self.words[word_idx] |= bits << bit_idx;
        if bit_idx + width > 64 {
            self.words[word_idx + 1] = bits >> (64 - bit_idx);
        }
        self.len += width;
    }

    #[inline(always)]
    fn as_mask(&self) -> MaskSlice<'_> {
        MaskSlice::from_words(&self.words[..self.len.div_ceil(64)], self.len)
    }
}

/// Returns the 0-based bit position of the `n`-th set bit in `word`.
#[cold]
fn nth_set_bit(mut word: u64, n: usize) -> usize {
    for _ in 0..n {
        word &= word - 1;
    }
    word.trailing_zeros() as usize
}

/// Returns the 0-based row offset of the `n`-th set bit in `mask`
/// (`n < mask.selected()`).
#[cold]
pub(super) fn nth_set_in_mask(mask: &MaskSlice<'_>, mut n: usize) -> usize {
    let mut pos = 0usize;
    while pos < mask.len() {
        let (raw, width) = mask.word_at(pos);
        let w = raw & low_bits(width as u32);
        let ones = w.count_ones() as usize;
        if ones > n {
            return pos + nth_set_bit(w, n);
        }
        n -= ones;
        pos += width;
    }
    unreachable!("nth_set_in_mask index out of bounds")
}

/// Returns the 0-based row offset of the `n`-th set bit across `words`, where
/// each word spans `lens[i]` rows (`1..=64`).
#[cold]
fn nth_set_in_words(words: &[u64], lens: &[u8], mut n: usize) -> usize {
    let mut pos = 0usize;
    for (&w, &len) in words.iter().zip(lens) {
        let ones = w.count_ones() as usize;
        if ones > n {
            return pos + nth_set_bit(w, n);
        }
        n -= ones;
        pos += len as usize;
    }
    unreachable!("nth_set_in_words index out of bounds")
}

/// Restores `levels` to `saved` advanced by `advance` rows after an early stop.
#[cold]
fn rewind_levels<'l>(
    levels: &mut LevelDecoder<'l>,
    mut saved: LevelDecoder<'l>,
    advance: usize,
) -> Result<()> {
    if advance > 0 {
        saved.skip(advance)?;
    }
    *levels = saved;
    Ok(())
}

/// Nullable loop of [`select_page_via_decode_masked_with`], packing mixed-null
/// words through [`for_each_nullable_chunk`].
fn select_page_nullable_with<S, FSkip, FNulls, FDecode>(
    state: &mut S,
    ctx: &mut SelectCtl<'_, '_>,
    skip: &mut FSkip,
    nulls: &mut FNulls,
    decode: &mut FDecode,
) -> Result<MaskedStep>
where
    FSkip: FnMut(&mut S, usize) -> Result<()>,
    FNulls: FnMut(&mut S, usize) -> Result<()>,
    FDecode: FnMut(&mut S, &ValueMask<'_>, &mut DecodeCtl<'_>) -> Result<MaskedStep>,
{
    let total = ctx.sel.len();
    let bounds = ctx.sel.selected_bounds().expect("nonempty selection");
    if bounds.start > 0 {
        let valid = ctx.levels.count_max(bounds.start)?;
        if valid > 0 {
            skip(state, valid)?;
        }
    }
    let active_end = bounds.end;
    let mut pos = bounds.start;
    let mut row_sel_valid = [0u64; MASKED_CHUNK_WORDS];
    let mut row_len = [0u8; MASKED_CHUNK_WORDS];
    let mut slot_bytes = [0u8; MASKED_CHUNK_WORDS * 8];
    while pos < active_end {
        let zero_rows = scan_zero_mask_words(ctx.sel, pos, active_end);
        if zero_rows > 0 {
            let valid = ctx.levels.count_max(zero_rows)?;
            if valid > 0 {
                skip(state, valid)?;
            }
            pos += zero_rows;
            if pos >= active_end {
                break;
            }
        }

        let rem = active_end - pos;
        let saved_levels = ctx.levels.clone();
        let all_valid = ctx.levels.skip_max_runs(rem)?;
        if all_valid > 0 {
            let sub = ctx.sel.subslice(pos, all_valid);
            let sel_vals = sub.selected();
            if sel_vals == 0 {
                skip(state, all_valid)?;
                pos += all_valid;
                continue;
            }
            let mask = ValueMask {
                vals: sub,
                slots: None,
            };
            let mut dctl = DecodeCtl {
                page: ctx.page,
                scratch_keys: ctx.scratch_keys,
                batch: ctx.batch,
            };
            let MaskedStep::Done(taken) = decode(state, &mask, &mut dctl)? else {
                unreachable!("decode_masked returned Fallback after can_select_masked succeeded");
            };
            if taken < sel_vals {
                let stop = nth_set_in_mask(&sub, taken);
                rewind_levels(ctx.levels, saved_levels, stop)?;
                return Ok(MaskedStep::Done(pos + stop));
            }
            pos += all_valid;
            continue;
        }

        let mut v_bytes = [0u8; MASKED_CHUNK_WORDS * 8];
        let mut n_words = 0usize;
        let mut chunk_rows = 0usize;
        while n_words < MASKED_CHUNK_WORDS && chunk_rows < rem {
            let (raw_w, raw_width) = ctx.sel.word_at(pos + chunk_rows);
            let width = raw_width.min(rem - chunk_rows);
            let w = raw_w & low_bits(width as u32);
            if w == 0 {
                break;
            }
            let v_word = decode_validity_word(ctx.levels, width, ctx.scratch)?;
            v_bytes[n_words * 8..n_words * 8 + 8].copy_from_slice(&v_word.to_le_bytes());
            row_len[n_words] = width as u8;
            n_words += 1;
            chunk_rows += width;
        }
        let mut val_bits = StackBits::<MASKED_CHUNK_WORDS>::new();
        let mut slot_bits = StackBits::<MASKED_CHUNK_WORDS>::new();
        let mut word_idx = 0usize;
        let mut sel_vals = 0usize;
        for_each_nullable_chunk::<true, _>(&v_bytes, chunk_rows, Some((*ctx.sel, pos)), |w| {
            let sel_valid = w.sel_word & w.valid_word;
            let sel_total = w.sel_word.count_ones() as usize;
            val_bits.push(w.dense_sel_word, w.valid_count);
            slot_bits.push(w.slot_valid_word, sel_total);
            row_sel_valid[word_idx] = sel_valid;
            word_idx += 1;
            sel_vals += sel_valid.count_ones() as usize;
            Ok(())
        })?;
        debug_assert_eq!(word_idx, n_words);
        debug_assert!(n_words > 0 && chunk_rows > 0);

        if sel_vals == 0 {
            if val_bits.len > 0 {
                skip(state, val_bits.len)?;
            }
            nulls(state, slot_bits.len)?;
            ctx.batch.null(slot_bits.len);
            pos += chunk_rows;
            continue;
        }

        let slots = if sel_vals == slot_bits.len {
            None
        } else {
            let n_slot_words = slot_bits.len.div_ceil(64);
            for (i, &word) in slot_bits.words[..n_slot_words].iter().enumerate() {
                slot_bytes[i * 8..i * 8 + 8].copy_from_slice(&word.to_le_bytes());
            }
            let mask =
                BitSlice::try_new(&slot_bytes[..slot_bits.len.div_ceil(8)], 0, slot_bits.len)?;
            Some(Slots::new(mask))
        };
        let mask = ValueMask {
            vals: val_bits.as_mask(),
            slots,
        };
        let mut dctl = DecodeCtl {
            page: ctx.page,
            scratch_keys: ctx.scratch_keys,
            batch: ctx.batch,
        };
        let MaskedStep::Done(taken) = decode(state, &mask, &mut dctl)? else {
            unreachable!("decode_masked returned Fallback after can_select_masked succeeded");
        };
        if taken < sel_vals {
            let stop = nth_set_in_words(&row_sel_valid[..n_words], &row_len[..n_words], taken);
            rewind_levels(ctx.levels, saved_levels, stop)?;
            return Ok(MaskedStep::Done(pos + stop));
        }
        pos += chunk_rows;
    }
    let tail = total - active_end;
    if tail > 0 {
        let valid = ctx.levels.count_max(tail)?;
        if valid > 0 {
            skip(state, valid)?;
        }
    }
    Ok(MaskedStep::Done(total))
}

/// Chunked row-to-value level-decoding driver backing [`ValueDecoder::select_page`]
/// and [`dict::DictFamily`]'s dictionary-key selection.
///
/// Non-nullable windows pass straight through in a single `decode` call without
/// chunking or copying. Nullable windows skip leading, trailing, and interior
/// zero-word runs, forward all-valid definition-level RLE runs whole, and pack
/// mixed-null words into stack-resident 512-row value and slot bitmaps via
/// [`for_each_nullable_chunk`], rewinding `ctx.levels` to the exact stopped row when
/// `decode` returns `taken < sel_vals`.
pub(super) fn select_page_via_decode_masked_with<S>(
    state: &mut S,
    ctx: &mut SelectCtl<'_, '_>,
    mut skip: impl FnMut(&mut S, usize) -> Result<()>,
    mut nulls: impl FnMut(&mut S, usize) -> Result<()>,
    mut decode: impl FnMut(&mut S, &ValueMask<'_>, &mut DecodeCtl<'_>) -> Result<MaskedStep>,
) -> Result<MaskedStep> {
    let total = ctx.sel.len();
    let sel_total = ctx.sel.selected();
    if sel_total == 0 {
        if total > 0 {
            let valid = if ctx.nullable {
                ctx.levels.count_max(total)?
            } else {
                total
            };
            if valid > 0 {
                skip(state, valid)?;
            }
        }
        return Ok(MaskedStep::Done(total));
    }
    if !ctx.nullable {
        let mask = ValueMask {
            vals: *ctx.sel,
            slots: None,
        };
        let mut dctl = DecodeCtl {
            page: ctx.page,
            scratch_keys: ctx.scratch_keys,
            batch: ctx.batch,
        };
        let MaskedStep::Done(taken) = decode(state, &mask, &mut dctl)? else {
            unreachable!("decode_masked returned Fallback after can_select_masked succeeded");
        };
        let consumed = if taken < sel_total {
            nth_set_in_mask(ctx.sel, taken)
        } else {
            total
        };
        return Ok(MaskedStep::Done(consumed));
    }

    select_page_nullable_with(state, ctx, &mut skip, &mut nulls, &mut decode)
}

/// Default [`ValueDecoder::select_page`] implementation dispatching through
/// [`ValueDecoder::can_select_masked`] and [`ValueDecoder::decode_masked`].
pub(super) fn select_page_via_decode_masked<D: ValueDecoder + ?Sized>(
    dec: &mut D,
    values: &mut BoundValues<'_, D>,
    ctx: &mut SelectCtl<'_, '_>,
) -> Result<MaskedStep> {
    if !dec.can_select_masked(values, ctx.sel) {
        return Ok(MaskedStep::Fallback);
    }
    let sel_total = ctx.sel.selected();
    if sel_total > 0 {
        dec.reserve(sel_total)?;
    }
    let mut state = (dec, values);
    select_page_via_decode_masked_with(
        &mut state,
        ctx,
        |(d, v), n| d.skip(v, n),
        |(d, _), n| d.nulls(n),
        |(d, v), mask, dctl| d.decode_masked(v, mask, dctl),
    )
}

/// Handles a [`ValueDecoder::decode_masked`] call with zero selected values by
/// skipping all `mask.vals.len()` encoded values and emitting null slots for
/// `mask.slots`, if present.
pub(super) fn skip_empty_masked<D: ValueDecoder + ?Sized>(
    dec: &mut D,
    values: &mut BoundValues<'_, D>,
    mask: &ValueMask<'_>,
    ctl: &mut DecodeCtl<'_>,
) -> Result<MaskedStep> {
    let total_vals = mask.vals.len();
    if total_vals > 0 {
        dec.skip(values, total_vals)?;
    }
    if let Some(slots) = mask.slots.as_ref() {
        dec.nulls(slots.len())?;
        ctl.batch.null(slots.len());
    }
    Ok(MaskedStep::Done(0))
}

/// Finalizes a [`ValueDecoder::decode_masked`] call after appending `taken`
/// dense selected values by spreading them into `mask.slots` (up to the slot
/// immediately before the `taken`-th valid slot on early stop) and updating
/// `ctl.batch` validity.
pub(super) fn finish_masked_slots(
    mask: &ValueMask<'_>,
    ctl: &mut DecodeCtl<'_>,
    taken: usize,
    spread: impl FnOnce(&Slots<'_>, usize) -> Result<usize>,
) -> Result<MaskedStep> {
    if let Some(slots) = mask.slots.as_ref() {
        let rows = if taken == 0 && slots.rows_for(0) == 0 {
            0
        } else {
            spread(slots, taken)?
        };
        if rows > 0 {
            ctl.batch.mask(slots.mask().window(0, rows)?);
        }
    } else if taken > 0 {
        ctl.batch.valid(taken);
    }
    Ok(MaskedStep::Done(taken))
}

/// Counts consecutive whole all-zero selection words starting at `pos` within
/// `pos..end`.
#[inline(always)]
fn scan_zero_mask_words(sel: &MaskSlice<'_>, pos: usize, end: usize) -> usize {
    let mut zero_rows = 0usize;
    while pos + zero_rows < end {
        let (w, width) = sel.word_at(pos + zero_rows);
        let take = width.min(end - (pos + zero_rows));
        let bits = if take == 64 {
            w
        } else {
            w & low_bits(take as u32)
        };
        if bits != 0 {
            break;
        }
        zero_rows += take;
    }
    zero_rows
}

/// Decodes `width` (`1..=64`) definition-level validity bits into the low bits
/// of a `u64`, reusing `scratch`.
#[inline(always)]
fn decode_validity_word(
    levels: &mut LevelDecoder<'_>,
    width: usize,
    scratch: &mut BitBuilder,
) -> Result<u64> {
    scratch.truncate(0);
    let nulls = levels.decode_validity(width, scratch)?;
    let full_mask = low_bits(width as u32);
    Ok(if nulls == 0 {
        full_mask
    } else if nulls == width {
        0
    } else {
        read_u64_le(scratch.as_slice(), 0) & full_mask
    })
}

/// Private sealing trait restricting [`DynValueDecoder`] implementations to
/// `crate::value`.
mod sealed {
    pub(crate) trait Sealed {}
    impl<F: super::ValueDecoder> Sealed for F {}
}

/// Opaque type-erased lifetime-free page values state stored inside leaf page
/// handles so page drivers do not monomorphize per value decoder.
pub(crate) struct ErasedValues(Box<dyn Any + Send>);

impl ErasedValues {
    #[inline(always)]
    pub(super) fn new<T: Any + Send + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }

    #[inline(always)]
    pub(super) fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref::<T>()
    }

    #[inline(always)]
    pub(super) fn downcast_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.0.downcast_mut::<T>()
    }
}

#[inline(always)]
fn downcast_values_ref<F: ValueDecoder>(
    values: &ErasedValues,
) -> &ValuesState<F::Encoded, F::Other> {
    values
        .downcast_ref::<ValuesState<F::Encoded, F::Other>>()
        .expect("page values type matches decoder")
}

#[inline(always)]
fn downcast_values_mut<F: ValueDecoder>(
    values: &mut ErasedValues,
) -> &mut ValuesState<F::Encoded, F::Other> {
    values
        .downcast_mut::<ValuesState<F::Encoded, F::Other>>()
        .expect("page values type matches decoder")
}

/// Object-safe wrapper around [`ValueDecoder`]. Every method runs at page or
/// batch granularity (thousands of rows per call), so one vtable dispatch per
/// page avoids ~150 monomorphizations of the leaf drivers with negligible
/// runtime cost. Optional capabilities (buffer-pool leasing, fused dictionary
/// predicate gather, deferred sparse dictionary resolution, and masked
/// selection) live directly on this trait as defaulted methods.
pub(crate) trait DynValueDecoder: sealed::Sealed + Send + 'static {
    /// Opens lifetime-free page value state over `section`, returning it inside
    /// an opaque [`ErasedValues`] handle.
    fn open_values(
        &mut self,
        encoding: EncodingCode,
        section: &[u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues>;

    fn max_rows(&self) -> usize;
    fn reserve(&mut self, rows: usize) -> Result<()>;
    fn dense(&mut self, values: &mut ErasedValues, page: &PageCtl<'_>, n: usize) -> Result<usize>;
    fn spaced(
        &mut self,
        values: &mut ErasedValues,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize>;
    fn nulls(&mut self, n: usize) -> Result<()>;
    fn skip(&mut self, values: &mut ErasedValues, section: &[u8], n: usize) -> Result<()>;
    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn>;
    fn finish_selected_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        self.finish_ir(nulls)
    }
    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>>;
    fn is_dictionary(&self, values: &ErasedValues) -> bool;
    /// Replaces the dictionary index cursor state stored inside `values`.
    fn replace_dictionary_indices(&self, values: &mut ErasedValues, indices: HybridState) -> bool;
    fn match_dict_page(
        &self,
        values: &mut ErasedValues,
        section: &[u8],
        levels: &mut LevelDecoder<'_>,
        demand: PageExtent<'_>,
        peek: bool,
        ctl: &mut DictMatchCtl<'_>,
    ) -> Result<Option<usize>>;
    fn plain_pos(&self, values: &ErasedValues) -> Option<usize>;
    fn set_plain_pos(&self, values: &mut ErasedValues, new_pos: usize) -> bool;
    fn prepare_pool(&mut self, _pool: &mut ColumnPool<'_>) {}
    fn release_pool(&mut self, _pool: &mut ColumnPool<'_>) {}
    fn supports_dict_select(&self) -> bool {
        false
    }
    fn select_matching_dict_page(
        &mut self,
        _values: &mut ErasedValues,
        _section: &[u8],
        _ctl: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        Ok(false)
    }
    fn supports_sparse_dict(&self) -> bool {
        false
    }
    fn resolve_sparse_dict(
        &mut self,
        _pages: &mut Pages,
        _dict_header: &DictionaryHeader,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<BitSlice<'_>>,
        _cursor_out: Option<&mut Option<SparseDictCursor>>,
    ) -> Result<()> {
        unreachable!("resolve_sparse_dict called when supports_sparse_dict is false")
    }
    fn gather_sparse_dict_cached(
        &mut self,
        _pages: &mut Pages,
        _dictionary: &mut Dictionary,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<BitSlice<'_>>,
    ) -> Result<()> {
        unreachable!("gather_sparse_dict_cached called when supports_sparse_dict is false")
    }
    fn select_page(
        &mut self,
        _values: &mut ErasedValues,
        _ctl: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        Ok(MaskedStep::Fallback)
    }
    fn decode_masked(
        &mut self,
        _values: &mut ErasedValues,
        _mask: &ValueMask<'_>,
        _ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        Ok(MaskedStep::Fallback)
    }
    fn as_views(&mut self) -> Option<&mut bytes::Views> {
        None
    }
}

impl<F: ValueDecoder> DynValueDecoder for F {
    fn open_values(
        &mut self,
        encoding: EncodingCode,
        section: &[u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues> {
        let v = values_of(self, encoding, section, dictionary, pages)?;
        Ok(ErasedValues::new(v))
    }

    fn max_rows(&self) -> usize {
        ValueDecoder::max_rows(self)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        ValueDecoder::reserve(self, rows)
    }

    fn dense(&mut self, values: &mut ErasedValues, page: &PageCtl<'_>, n: usize) -> Result<usize> {
        let section = rest(page.buffer().as_slice(), page.values_start());
        downcast_values_mut::<F>(values)
            .with_bound(section, |bound| ValueDecoder::dense(self, bound, page, n))
    }

    fn spaced(
        &mut self,
        values: &mut ErasedValues,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let section = rest(page.buffer().as_slice(), page.values_start());
        downcast_values_mut::<F>(values).with_bound(section, |bound| {
            ValueDecoder::spaced(self, bound, page, slots)
        })
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        ValueDecoder::nulls(self, n)
    }

    fn skip(&mut self, values: &mut ErasedValues, section: &[u8], n: usize) -> Result<()> {
        downcast_values_mut::<F>(values)
            .with_bound(section, |bound| ValueDecoder::skip(self, bound, n))
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        ValueDecoder::finish_ir(self, nulls)
    }

    fn finish_selected_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        ValueDecoder::finish_selected_ir(self, nulls)
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        ValueDecoder::dictionary_column(self, body, n)
    }

    fn is_dictionary(&self, values: &ErasedValues) -> bool {
        downcast_values_ref::<F>(values)
            .dictionary_indices_ref()
            .is_some()
    }

    fn replace_dictionary_indices(&self, values: &mut ErasedValues, indices: HybridState) -> bool {
        if let Some(val_indices) = downcast_values_mut::<F>(values).dictionary_indices_mut() {
            *val_indices = indices;
            true
        } else {
            false
        }
    }

    fn match_dict_page(
        &self,
        values: &mut ErasedValues,
        section: &[u8],
        levels: &mut LevelDecoder<'_>,
        demand: PageExtent<'_>,
        peek: bool,
        ctl: &mut DictMatchCtl<'_>,
    ) -> Result<Option<usize>> {
        let Some(indices_state) = downcast_values_mut::<F>(values).dictionary_indices_mut() else {
            return Ok(None);
        };
        indices_state
            .with_decoder(section, |indices| {
                match_dict_extent(levels, indices, demand, peek, ctl)
            })
            .map(Some)
    }

    fn plain_pos(&self, values: &ErasedValues) -> Option<usize> {
        match downcast_values_ref::<F>(values) {
            ValuesState::Plain { pos } => Some(*pos),
            _ => None,
        }
    }

    fn set_plain_pos(&self, values: &mut ErasedValues, new_pos: usize) -> bool {
        match downcast_values_mut::<F>(values) {
            ValuesState::Plain { pos } => {
                *pos = new_pos;
                true
            }
            _ => false,
        }
    }

    fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        ValueDecoder::prepare_pool(self, pool);
    }

    fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        ValueDecoder::release_pool(self, pool);
    }

    fn supports_dict_select(&self) -> bool {
        ValueDecoder::supports_dict_select(self)
    }

    fn select_matching_dict_page(
        &mut self,
        values: &mut ErasedValues,
        section: &[u8],
        ctl: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        downcast_values_mut::<F>(values).with_bound(section, |bound| {
            ValueDecoder::select_matching_dict_page(self, bound, ctl)
        })
    }

    fn supports_sparse_dict(&self) -> bool {
        ValueDecoder::supports_sparse_dict(self)
    }

    fn resolve_sparse_dict(
        &mut self,
        pages: &mut Pages,
        dict_header: &DictionaryHeader,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<BitSlice<'_>>,
        cursor_out: Option<&mut Option<SparseDictCursor>>,
    ) -> Result<()> {
        ValueDecoder::resolve_sparse_dict(
            self,
            pages,
            dict_header,
            keys,
            slots,
            slots_validity,
            cursor_out,
        )
    }

    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut Pages,
        dictionary: &mut Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<BitSlice<'_>>,
    ) -> Result<()> {
        ValueDecoder::gather_sparse_dict_cached(
            self,
            pages,
            dictionary,
            keys,
            slots,
            slots_validity,
        )
    }

    fn select_page(
        &mut self,
        values: &mut ErasedValues,
        ctl: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        let page = ctl.page;
        let section = rest(page.buffer().as_slice(), page.values_start());
        downcast_values_mut::<F>(values)
            .with_bound(section, |bound| ValueDecoder::select_page(self, bound, ctl))
    }

    fn decode_masked(
        &mut self,
        values: &mut ErasedValues,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        let page = ctl.page;
        let section = rest(page.buffer().as_slice(), page.values_start());
        downcast_values_mut::<F>(values).with_bound(section, |bound| {
            ValueDecoder::decode_masked(self, bound, mask, ctl)
        })
    }

    fn as_views(&mut self) -> Option<&mut bytes::Views> {
        ValueDecoder::as_views(self)
    }
}

/// Outcome of [`ValueDecoder::select_page`] and [`ValueDecoder::decode_masked`].
pub(crate) enum MaskedStep {
    /// Specialized masked fast path completed and advanced by `usize` rows or
    /// selected values.
    Done(usize),
    /// No specialized masked fast path applies; zero state was modified.
    Fallback,
}

/// Control flow for emitting one selected value inside [`select_dict_values`]
/// and byte-array value-space scanners.
pub(crate) enum DictEmit {
    /// Emitted the value; continue scanning.
    Continue,
    /// Batch budget reached before emitting this value; stop before this row.
    Stop,
}

/// Prepares a tightened [`WordMask`] over `vals` for dense dictionary-gather
/// kernels (`select_dict_dense_mask` / `select_dict_views_dense_mask`),
/// advancing `indices` past any leading unselected prefix (or all `vals.len()`
/// entries when empty) and returning `(mask, trailing_skips)`.
#[inline]
pub(super) fn enter_dict_dense_mask<'a>(
    vals: &MaskSlice<'a>,
    indices: &mut HybridDecoder<'_>,
) -> Result<Option<(WordMask<'a>, usize)>> {
    let total = vals.len();
    let Some((bounds, mask)) = selected_word_mask(vals)? else {
        if total > 0 {
            indices.skip(total)?;
        }
        return Ok(None);
    };
    if bounds.start > 0 {
        indices.skip(bounds.start)?;
    }
    Ok(Some((mask, total - bounds.end)))
}

/// Value-space 64-bit word-mask dictionary index selection helper.
///
/// Coalesces consecutive all-zero words into a single [`HybridDecoder::skip`].
/// When `CAN_STOP` is `false`, batches up to 16 consecutive non-zero words
/// (1024 values) per [`HybridDecoder::decode_checked`] without cloning
/// `indices`. When `CAN_STOP` is `true`, processes one non-zero word at a time
/// and rewinds `indices` immediately before the stopped entry on
/// [`DictEmit::Stop`], returning the number of accepted selected values.
pub(super) fn select_dict_values<const CAN_STOP: bool>(
    vals: &MaskSlice<'_>,
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    scratch_keys: &mut Vec<u32>,
    mut emit: impl FnMut(u32) -> Result<DictEmit>,
) -> Result<usize> {
    const CHUNK_WORDS: usize = 16;

    let total = vals.len();
    let mut pos = 0usize;
    let mut taken = 0usize;
    while pos < total {
        let zero_vals = scan_zero_mask_words(vals, pos, total);
        if zero_vals > 0 {
            indices.skip(zero_vals)?;
            pos += zero_vals;
            if pos >= total {
                break;
            }
        }

        if !CAN_STOP {
            let mut words = [(0u64, 0usize); CHUNK_WORDS];
            let mut n_words = 0usize;
            let mut chunk_vals = 0usize;
            while n_words < CHUNK_WORDS && pos + chunk_vals < total {
                let (raw, width) = vals.word_at(pos + chunk_vals);
                let w = raw & low_bits(width as u32);
                if w == 0 {
                    break;
                }
                words[n_words] = (w, width);
                n_words += 1;
                chunk_vals += width;
            }
            debug_assert!(n_words > 0 && chunk_vals > 0);
            scratch_keys.clear();
            indices.decode_checked(chunk_vals, dict_len as u32, scratch_keys)?;
            let mut base = 0usize;
            for &(w, width) in &words[..n_words] {
                let mut bits = w;
                if bits == low_bits(width as u32) {
                    for &k in &scratch_keys[base..base + width] {
                        let _ = emit(k)?;
                    }
                    taken += width;
                } else {
                    while bits != 0 {
                        let i = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let _ = emit(scratch_keys[base + i])?;
                        taken += 1;
                    }
                }
                base += width;
            }
            pos += chunk_vals;
            continue;
        }

        let (raw, width) = vals.word_at(pos);
        let w = raw & low_bits(width as u32);
        debug_assert!(w != 0 && width > 0);
        let saved_indices = indices.clone();
        scratch_keys.clear();
        indices.decode_checked(width, dict_len as u32, scratch_keys)?;
        let mut bits = w;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if matches!(emit(scratch_keys[i])?, DictEmit::Stop) {
                let mut rewound = saved_indices;
                if i > 0 {
                    rewound.skip(i)?;
                }
                *indices = rewound;
                return Ok(taken);
            }
            taken += 1;
        }
        pos += width;
    }
    Ok(taken)
}

/// The value decoder of a leaf read as `Null`: its levels count, its values
/// are never decoded.
#[derive(Default)]
pub(crate) struct NullValues {
    len: usize,
}

impl ValueDecoder for NullValues {
    type Dict = ();
    type Encoded = ();
    type Other = ();

    fn encoded(
        &self,
        _encoding: Encoding,
        _section: &[u8],
        _dictionary: DictCtl<'_>,
    ) -> Option<Result<()>> {
        Some(Ok(()))
    }

    fn other(&self, _encoding: Encoding, _section: &[u8]) -> Option<Result<()>> {
        Some(Ok(()))
    }

    fn reserve(&mut self, _rows: usize) -> Result<()> {
        Ok(())
    }

    fn dense(
        &mut self,
        _values: &mut Values<'_, (), ()>,
        _page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        self.len += n;
        Ok(n)
    }

    fn spaced(
        &mut self,
        _values: &mut Values<'_, (), ()>,
        _page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        self.len += slots.len();
        Ok(slots.len())
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.len += n;
        Ok(())
    }

    fn skip(&mut self, _values: &mut Values<'_, (), ()>, _n: usize) -> Result<()> {
        Ok(())
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        let len = std::mem::take(&mut self.len);
        check_nulls_len(len, nulls.as_ref())?;
        Ok(IrColumn::from_null(len))
    }
}
