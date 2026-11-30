//! The driver of a column chunk read: pages, levels and validity, generic
//! over the [`Family`] that decodes the values into the batch's buffers.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, NullArray};
use arrow_buffer::bit_chunk_iterator::{BitChunks, UnalignedBitChunk};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer};
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_kernel::bitpack::{low_bits, read_u64_le, unpack};
use par1_kernel::byte_stream_split::ByteStreamSplitDecoder;
use par1_kernel::delta::{
    DeltaBitPackDecoder, DeltaByteArrayDecoder, DeltaLengthDecoder, DeltaValue,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, Run};
use par1_kernel::spread::Validity;

use super::page::{DataHeader, DataKind, DictionaryHeader, Page, PageMetrics, Pages, SparsePage};
use crate::compact::compact_array;
use crate::selection::{MaskSlice, WindowSelection};

/// The values section of a data page, with the position of the next value:
/// PLAIN, in the dictionary (or boolean `RLE`) encoding of its [`Family`],
/// which `E` decodes, or in a DELTA encoding or BYTE_STREAM_SPLIT, which `X`
/// decodes.
///
/// Each method of a family matches on it once per call, never per value.
pub(super) enum Values<'a, E, X> {
    /// PLAIN values from byte `pos` of `data` (from bit `pos` for booleans).
    Plain { data: &'a [u8], pos: usize },
    /// The family's other encoding: dictionary indices ([`Indices`]), or
    /// `RLE` for booleans.
    Encoded(E),
    /// `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`
    /// or `BYTE_STREAM_SPLIT`, those of them the physical type allows.
    Other(X),
}

/// The decoder of the other encodings of a family that has none: no value
/// of it is ever made.
pub(super) enum Never {}

impl Never {
    /// Any type, from the value that does not exist.
    pub(super) fn absurd<T>(&self) -> T {
        #[expect(
            clippy::uninhabited_references,
            reason = "a reference to a `Never` is never made either"
        )]
        match *self {}
    }
}

/// An `INT32` (`T` = `i32`) or `INT64` (`i64`) values section in
/// `DELTA_BINARY_PACKED` or `BYTE_STREAM_SPLIT`.
pub(super) enum IntValues<'a, T: DeltaValue> {
    Delta(DeltaBitPackDecoder<'a, T>),
    Split(ByteStreamSplitDecoder<'a>),
}

impl<'a, T: DeltaValue> IntValues<'a, T> {
    /// The decoder of `section` in `encoding`, `None` if it is not one of
    /// the two.
    pub(super) fn new(encoding: Encoding, section: &'a [u8]) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_BINARY_PACKED => {
                Some(DeltaBitPackDecoder::try_new(section).map(Self::Delta))
            }
            Encoding::BYTE_STREAM_SPLIT => {
                Some(ByteStreamSplitDecoder::try_new(section, size_of::<T>()).map(Self::Split))
            }
            _ => None,
        }
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Delta(d) => d.skip(n),
            Self::Split(d) => d.skip(n),
        }
    }
}

/// A `FIXED_LEN_BYTE_ARRAY` values section in `DELTA_BYTE_ARRAY` or
/// `BYTE_STREAM_SPLIT`.
#[expect(
    clippy::large_enum_variant,
    reason = "one per data page, which holds it once: its size does not matter"
)]
pub(super) enum FlbaValues<'a> {
    Bytes(DeltaByteArrayDecoder<'a>),
    Split(ByteStreamSplitDecoder<'a>),
}

impl<'a> FlbaValues<'a> {
    /// The decoder of `section` in `encoding`, of values of `width` bytes;
    /// `None` if it is not one of the two.
    pub(super) fn new(encoding: Encoding, section: &'a [u8], width: usize) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_BYTE_ARRAY => {
                Some(DeltaByteArrayDecoder::try_new(section).map(Self::Bytes))
            }
            Encoding::BYTE_STREAM_SPLIT => {
                Some(ByteStreamSplitDecoder::try_new(section, width).map(Self::Split))
            }
            _ => None,
        }
    }

    /// Appends the bytes of the next `n` values, of `width` bytes (that of
    /// [`Self::new`]), to `out`: those of PLAIN values.
    pub(super) fn decode_fixed(&mut self, n: usize, width: usize, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Bytes(d) => d.decode_fixed(n, width, out),
            Self::Split(d) => d.decode_fixed(n, out),
        }
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Bytes(d) => d.skip(n),
            Self::Split(d) => d.skip(n),
        }
    }
}

/// A `BYTE_ARRAY` values section in `DELTA_LENGTH_BYTE_ARRAY` or
/// `DELTA_BYTE_ARRAY`.
pub(super) enum ByteValues<'a> {
    Length(DeltaLengthDecoder<'a>),
    Bytes(DeltaByteArrayDecoder<'a>),
}

impl<'a> ByteValues<'a> {
    /// The decoder of `section` in `encoding`, `None` if it is not one of
    /// the two.
    pub(super) fn new(encoding: Encoding, section: &'a [u8]) -> Option<Result<Self>> {
        match encoding {
            Encoding::DELTA_LENGTH_BYTE_ARRAY => {
                Some(DeltaLengthDecoder::try_new(section).map(Self::Length))
            }
            Encoding::DELTA_BYTE_ARRAY => {
                Some(DeltaByteArrayDecoder::try_new(section).map(Self::Bytes))
            }
            _ => None,
        }
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Length(d) => d.skip(n),
            Self::Bytes(d) => d.skip(n),
        }
    }
}

/// The PLAIN bytes of `data` from `pos` on.
pub(super) fn rest(data: &[u8], pos: usize) -> &[u8] {
    data.get(pos..).unwrap_or_default()
}

/// Reserves room for `n` more values, or an error.
pub(super) fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.try_reserve(n)
        .map_err(|e| ParquetError::General(format!("cannot allocate {n} values: {e}")))
}

/// The encoding of `code`, or an error if the Parquet format defines no
/// encoding of that code.
pub(super) fn known(code: EncodingCode) -> Result<Encoding> {
    code.known().ok_or_else(|| {
        ParquetError::General(format!(
            "encoding {} is not one the Parquet format defines",
            code.code()
        ))
    })
}

/// The error of the values of a data page in `encoding`, which the family
/// of the column does not decode: invalid if the format does not allow it
/// for the physical type of the column (`RLE` is only for booleans, which
/// accept it, `BIT_PACKED` only for levels, and the DELTA encodings and
/// BYTE_STREAM_SPLIT for the types whose families decode them), not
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
        | Encoding::BYTE_STREAM_SPLIT => ParquetError::General(format!(
            "{encoding} is not a valid encoding of the values of this column's physical type"
        )),
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => ParquetError::NYI(format!(
            "Decoding {encoding} pages of this column type is not implemented yet"
        )),
        e => ParquetError::NYI(format!("Decoding {e} pages is not implemented yet")),
    }
}

/// Dictionary indices and the dictionary they select from.
pub(super) struct Indices<'a, D> {
    pub(super) indices: HybridDecoder<'a>,
    pub(super) dict: Arc<D>,
}

/// How a dictionary-filter evaluation interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictEvalMode {
    /// Only bypass whole 0-match dictionary-encoded pages without decompressing
    /// them; if any entry (or NULL) can match, fall back to row-level decoding.
    SkipOnly,
    /// Evaluate the predicate directly on dictionary keys without materializing
    /// column values (for exclusive filter-only columns).
    FilterOnly,
    /// Decode the output array once while evaluating the cached dictionary
    /// predicate mask on the page's keys (for `ArrayEvaluator` filters on
    /// filter-and-output columns).
    MaterializeOutput,
}

/// Outcome of attempting dictionary-level filter evaluation on the next rows.
pub(crate) enum DictFilterOutcome {
    /// Evaluated the predicate on the next `mask.len()` rows (advancing the
    /// reader cursor by `mask.len()`), without materializing a column array.
    Evaluated(BooleanBuffer),
    /// Evaluated the predicate on the next `mask.len()` rows while decoding
    /// their output array in a single pass (advancing the reader cursor by
    /// `mask.len()`).
    EvaluatedWithArray {
        array: ArrayRef,
        mask: BooleanBuffer,
    },
    /// Dictionary evaluation did not apply; zero rows were consumed and the
    /// caller should fall back to standard row-level evaluation.
    Fallback,
}

/// Cache key for pre-evaluated dictionary filter masks:
/// `(filter_id, target_type)` for static filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictFilterKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Target Arrow type of the decoded column.
    pub(crate) target_type: DataType,
}

/// Pre-evaluated predicate result over every entry of a column chunk's
/// dictionary page.
#[derive(Debug, Clone)]
struct DictFilterCache {
    /// Packed 64-bit bitset of matching dictionary entry indices.
    mask: Vec<u64>,
    /// Number of dictionary entries matching the predicate.
    match_count: usize,
    /// The sole matching dictionary index when `match_count == 1`.
    single_hit: Option<u32>,
    /// Whether a NULL value satisfies the predicate.
    null_matches: bool,
    /// Number of entries in the dictionary page.
    dict_len: usize,
}

impl DictFilterCache {
    /// Bytes charged for one logical cache entry, including the key and Arc,
    /// the Arc allocation (value and two reference counts), and mask words.
    fn entry_bytes(dict_len: usize) -> usize {
        size_of::<(DictFilterKey, Arc<Self>)>()
            .saturating_add(size_of::<Self>() + 2 * size_of::<usize>())
            .saturating_add(dict_len.div_ceil(64) * size_of::<u64>())
    }

    /// Builds a [`DictFilterCache`] from a per-dictionary-entry `BooleanBuffer`.
    fn from_mask(buf: &BooleanBuffer, null_matches: bool) -> Self {
        let dict_len = buf.len();
        let mut mask = vec![0u64; dict_len.div_ceil(64)];
        let mut match_count = 0usize;
        let mut single_hit: Option<u32> = None;

        let chunks = buf.bit_chunks();
        for (word_idx, word) in chunks.iter().enumerate() {
            mask[word_idx] = word;
            let ones = word.count_ones() as usize;
            if ones > 0 {
                if match_count == 0 && ones == 1 {
                    single_hit = u32::try_from(word_idx * 64 + word.trailing_zeros() as usize).ok();
                } else {
                    single_hit = None;
                }
                match_count += ones;
            }
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            let tail_mask = (1u64 << rem) - 1;
            let word = chunks.remainder_bits() & tail_mask;
            let word_idx = mask.len() - 1;
            mask[word_idx] = word;
            let ones = word.count_ones() as usize;
            if ones > 0 {
                if match_count == 0 && ones == 1 {
                    single_hit = u32::try_from(word_idx * 64 + word.trailing_zeros() as usize).ok();
                } else {
                    single_hit = None;
                }
                match_count += ones;
            }
        }
        if match_count != 1 {
            single_hit = None;
        }
        Self {
            mask,
            match_count,
            single_hit,
            null_matches,
            dict_len,
        }
    }

    /// Returns whether dictionary entry `idx` (`idx < dict_len`) matched.
    #[inline(always)]
    fn matches_key(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.mask[i / 64] >> (i % 64)) & 1 != 0
    }
}

/// Cached dictionary page state, decoded Arrow array, and per-filter bitsets
/// for dictionary-level filter evaluation.
struct DictEvalState {
    /// Decompressed PLAIN body of the dictionary page kept only while
    /// [`Dictionary::decoded`] is still `None`, so [`DictionaryCtx::get`]
    /// takes it without re-decompressing and releases it immediately.
    body: Option<Buffer>,
    /// Number of entries in the dictionary page.
    len: usize,
    /// Decoded dictionary array for filter pre-evaluation.
    array: ArrayRef,
    /// Bytes charged for the array, excluding any buffer backed by input.
    array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    body_bytes: usize,
    /// Cached masks for static filters.
    cache: HashMap<DictFilterKey, Arc<DictFilterCache>>,
}

impl DictEvalState {
    fn bytes_with_next_entry(&self) -> usize {
        self.array_bytes
            .saturating_add(self.body_bytes)
            .saturating_add(
                self.cache
                    .len()
                    .saturating_add(1)
                    .saturating_mul(DictFilterCache::entry_bytes(self.len)),
            )
    }
}

/// The dictionary page of a chunk: its header until a dictionary-encoded
/// data page is loaded, then its entries, shared by the pages that use it.
pub(super) struct Dictionary<D> {
    pending: Option<DictionaryHeader>,
    decoded: Option<Arc<D>>,
    eval: Option<DictEvalState>,
    /// Set once dictionary pre-evaluation is permanently disabled for this
    /// chunk (for example budget exceeded, overflow, or lossy entries).
    eval_disabled: bool,
}

impl<D> Dictionary<D> {
    /// The dictionary of a chunk before its first page.
    pub(super) fn new() -> Self {
        Self {
            pending: None,
            decoded: None,
            eval: None,
            eval_disabled: false,
        }
    }

    /// Keeps the dictionary page `header` for later.
    pub(super) fn keep(&mut self, header: DictionaryHeader) {
        self.pending = Some(header);
    }
}

/// The decoder of the values section `section` of a data page in
/// `encoding`, for `family`: PLAIN, the family's other encoding, with the
/// chunk's dictionary decoded from `pages` if it needs it, or a DELTA
/// encoding or BYTE_STREAM_SPLIT.
pub(super) fn values_of<'a, F: Family>(
    family: &F,
    encoding: EncodingCode,
    section: &'a [u8],
    dictionary: &mut Dictionary<F::Dict>,
    pages: &mut Pages,
) -> Result<Values<'a, F::Encoded<'a>, F::Other<'a>>> {
    match known(encoding)? {
        Encoding::PLAIN => Ok(Values::Plain {
            data: section,
            pos: 0,
        }),
        e @ (Encoding::DELTA_BINARY_PACKED
        | Encoding::DELTA_LENGTH_BYTE_ARRAY
        | Encoding::DELTA_BYTE_ARRAY
        | Encoding::BYTE_STREAM_SPLIT) => match family.other(e, section) {
            Some(decoder) => Ok(Values::Other(decoder?)),
            None => Err(not_decoded(e)),
        },
        e => {
            let dictionary = DictionaryCtx { dictionary, pages };
            match family.encoded(e, section, dictionary) {
                Some(decoder) => Ok(Values::Encoded(decoder?)),
                None => Err(not_decoded(e)),
            }
        }
    }
}

/// The header of the next data page of `pages`, keeping a dictionary page
/// before it in `dictionary` for later.
#[inline]
pub(super) fn next_data_page<D>(
    pages: &mut Pages,
    dictionary: &mut Dictionary<D>,
) -> Result<Option<DataHeader>> {
    while let Some(page) = pages.next()? {
        match page {
            Page::Dictionary(header) => dictionary.keep(header),
            Page::Data(header) => return Ok(Some(header)),
        }
    }
    Ok(None)
}

/// The level blocks at the front of the body `data` of a Data Page v2,
/// whose header gives them `rep_len` and `def_len` bytes: the repetition
/// levels, the definition levels, and where the values start.
#[inline(always)]
pub(super) fn v2_levels(
    data: &[u8],
    rep_len: usize,
    def_len: usize,
) -> Result<(&[u8], &[u8], usize)> {
    let end = rep_len.checked_add(def_len);
    // The definition levels first: once they are in `data`, so are the
    // repetition levels before them, and a caller that does not use those
    // checks nothing more
    let levels = end.and_then(|end| {
        let def = data.get(rep_len..end)?;
        Some((data.get(..rep_len)?, def, end))
    });
    levels.ok_or_else(|| {
        ParquetError::EOF(format!(
            "levels of {rep_len} and {def_len} bytes overrun a page of {} bytes",
            data.len()
        ))
    })
}

/// The dictionary of a chunk, for a family that builds the decoder of a
/// dictionary-encoded page: see [`Self::get`].
pub(super) struct DictionaryCtx<'c, D> {
    dictionary: &'c mut Dictionary<D>,
    pages: &'c mut Pages,
}

impl<'c, D> DictionaryCtx<'c, D> {
    /// The pages of this context with `dictionary` in place of the chunk's,
    /// for a family that hands a page in an encoding that is not the
    /// dictionary to the family it wraps.
    pub(super) fn with<'d, E>(self, dictionary: &'d mut Dictionary<E>) -> DictionaryCtx<'d, E>
    where
        'c: 'd,
    {
        DictionaryCtx {
            dictionary,
            pages: self.pages,
        }
    }

    /// The entries of the dictionary, decoded by `decode` from the PLAIN
    /// body of the dictionary page and its number of entries the first
    /// time; an error if the chunk has no dictionary page.
    pub(super) fn get(self, decode: impl FnOnce(&Buffer, usize) -> Result<D>) -> Result<Arc<D>> {
        if let Some(dict) = &self.dictionary.decoded {
            return Ok(Arc::clone(dict));
        }
        if let Some(eval) = self.dictionary.eval.as_mut()
            && let Some(body) = eval.body.take()
        {
            eval.body_bytes = 0;
            let dict = Arc::new(decode(&body, eval.len)?);
            self.dictionary.decoded = Some(Arc::clone(&dict));
            return Ok(dict);
        }
        // Keep the lightweight header slice in `pending` (no extra heap
        // allocation) so a later `eval_dict_filter` can still open the
        // dictionary if needed, without pinning the decompressed body on
        // unfiltered or output-only chunks.
        let Some(header) = self.dictionary.pending.as_ref() else {
            return Err(ParquetError::General(
                "dictionary-encoded data page in a column chunk without a dictionary page"
                    .to_string(),
            ));
        };
        match known(header.encoding)? {
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY => {}
            e => {
                return Err(ParquetError::General(format!(
                    "dictionary page in {e}, not PLAIN"
                )));
            }
        }
        let body = self.pages.body(&header.body)?;
        let len = header.num_values as usize;
        let dict = Arc::new(decode(&body, len)?);
        self.dictionary.decoded = Some(Arc::clone(&dict));
        Ok(dict)
    }
}

/// The [`Family::encoded`] of a family whose other encoding is the
/// dictionary: the indices of a page in `encoding` `PLAIN_DICTIONARY` or
/// `RLE_DICTIONARY` in `section`, with the dictionary, which `decode`
/// decodes from the dictionary page; `None` for another encoding.
pub(super) fn indices<'a, D>(
    encoding: Encoding,
    section: &'a [u8],
    dictionary: DictionaryCtx<'_, D>,
    decode: impl FnOnce(&Buffer, usize) -> Result<D>,
) -> Option<Result<Indices<'a, D>>> {
    match encoding {
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => {
            Some(dictionary.get(decode).and_then(|dict| {
                Ok(Indices {
                    indices: HybridDecoder::dictionary_indices(section)?,
                    dict,
                })
            }))
        }
        _ => None,
    }
}

/// The entries of a dictionary that a read must not return: those that the
/// conversion to the target refuses (an `INTERVAL` that would lose a part).
/// A read of rows that select one fails with its error; a read whose rows
/// do not, or a skip, does not.
pub(super) struct Lossy {
    /// Whether each entry is refused.
    refused: Vec<bool>,
    /// The error of a refused entry.
    error: Box<dyn Fn(usize) -> ParquetError + Send + Sync>,
}

impl Lossy {
    /// The entries `refused` of a dictionary, whose errors `error` makes;
    /// `None` if none is.
    pub(super) fn new(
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
    pub(super) fn check(&self, indices: &[u32]) -> Result<()> {
        let refused = |&i: &u32| self.refused.get(i as usize).copied().unwrap_or(false);
        if !indices.iter().fold(false, |any, i| any | refused(i)) {
            return Ok(());
        }
        let first = indices.iter().find(|i| refused(i)).copied().unwrap_or(0);
        Err((self.error)(first as usize))
    }

    /// Checks the next `n` indices of `indices` as [`Self::check`] does,
    /// without consuming them, with `buf` for them.
    pub(super) fn check_next(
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

/// The page that values come from.
pub(super) struct PageCtx<'a> {
    /// The body of the page, levels included.
    pub(super) buffer: &'a Buffer,
    /// Where the values section starts in `buffer`.
    pub(super) values_start: usize,
    /// A number unique to the page among the pages of the chunk.
    pub(super) id: u64,
    /// The rows of the page not read yet, those being decoded included: at
    /// least its values left.
    pub(super) rows_left: usize,
}

/// The validity of some slots of a page: bit `i` of `bits` is slot `i`, and
/// `valid` of the `len` slots are set.
pub(super) struct Slots<'a> {
    pub(super) bits: &'a [u8],
    pub(super) len: usize,
    pub(super) valid: usize,
}

impl Slots<'_> {
    /// The validity of the first `rows` slots.
    pub(super) fn validity(&self, rows: usize) -> Result<Validity<'_>> {
        Validity::new(self.bits, 0, rows.min(self.len))
    }

    /// The number of slots before the slot of valid value `t`, that is the
    /// slots that hold the first `t` valid values and the nulls after them:
    /// `len` when there are at most `t` valid slots.
    pub(super) fn rows_for(&self, t: usize) -> usize {
        rows_for(self.bits, self.len, t)
    }
}

/// [`Slots::rows_for`].
fn rows_for(bits: &[u8], len: usize, t: usize) -> usize {
    let chunks = BitChunks::new(bits, 0, len);
    let words = chunks
        .iter()
        .chain(std::iter::once(chunks.remainder_bits()));
    let mut left = t;
    for (w, word) in words.enumerate() {
        let ones = word.count_ones() as usize;
        if ones > left {
            let mut m = word;
            for _ in 0..left {
                m &= m - 1;
            }
            return (64 * w + m.trailing_zeros() as usize).min(len);
        }
        left -= ones;
    }
    len
}

/// Decoding of the values of a column of one physical type to one Arrow
/// type: the buffers of the batch being built, and how each encoding of a
/// page appends to them.
///
/// Every method appends to the batch's buffers and advances `values`; on an
/// error the reader is not used again, so neither needs restoring.
pub(super) trait Family: Send + 'static {
    /// The decoded dictionary page, for a family whose other encoding is
    /// the dictionary.
    type Dict: Send + Sync + 'static;
    /// The decoder of the family's encoding besides PLAIN.
    type Encoded<'a>: Send;
    /// The decoder of the DELTA encodings and BYTE_STREAM_SPLIT that the
    /// physical type allows ([`Never`] for none).
    type Other<'a>: Send;

    /// The decoder of the values section `section` of a page in `encoding`
    /// (not PLAIN), if that is the family's other encoding; `dictionary`
    /// gives the chunk's dictionary to the dictionary encodings.
    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, Self::Dict>,
    ) -> Option<Result<Self::Encoded<'a>>>;

    /// The decoder of the values section `section` of a page in `encoding`,
    /// a DELTA encoding or BYTE_STREAM_SPLIT, if the physical type allows
    /// it.
    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<Self::Other<'a>>>;

    /// The most rows a batch holds, at least 1.
    fn max_rows(&self) -> usize {
        usize::MAX
    }

    /// Reserves room for `rows` more slots, ahead of decoding them.
    fn reserve(&mut self, rows: usize) -> Result<()>;

    /// Appends `n` slots of the next `n` values; returns how many it took,
    /// fewer than `n` only if 32-bit offsets would overflow, the batch
    /// reached its cap on value bytes, or (for a flat column read as an
    /// Arrow dictionary) the batch holds slots of another kind of page,
    /// with exactly those values consumed.
    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize>;

    /// Appends one slot per slot of `slots`, with the next value at a valid
    /// slot; returns how many slots it took, fewer than `slots.len` only as
    /// [`Self::dense`] does, with exactly their values consumed.
    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize>;

    /// Appends `n` null slots.
    fn nulls(&mut self, n: usize) -> Result<()>;

    /// Skips the next `n` values.
    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()>;

    /// Takes the batch of `len` slots as an array, leaving the buffers empty.
    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef>;

    /// The `n` PLAIN values of the dictionary page `body` as one array, for
    /// a column read as an Arrow dictionary, and the entries that a read
    /// must not return; `None` if the values do not fit one array. The
    /// family holds no slot before, and holds none after.
    fn dictionary_array(
        &mut self,
        body: &Buffer,
        n: usize,
    ) -> Result<Option<(ArrayRef, Option<Lossy>)>> {
        let mut values = Values::Plain {
            data: body.as_slice(),
            pos: 0,
        };
        let page = PageCtx {
            buffer: body,
            values_start: 0,
            id: u64::MAX,
            rows_left: n,
        };
        let taken = self.dense(&mut values, &page, n)?;
        if taken < n {
            // The bytes are not kept: they do not fit one array
            let _ = self.finish(taken, None);
            return Ok(None);
        }
        Ok(Some((self.finish(n, None)?, None)))
    }

    /// Mutable access to the dictionary index decoder when `values` is a
    /// dictionary-encoded page; `None` otherwise.
    fn dictionary_indices_mut<'a, 'b>(
        _values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        None
    }

    /// Optional encoding-specialized scattered selective decode for `sel.len()`
    /// rows of the current data page (`sel.len() <= page.rows_left`).
    ///
    /// When [`SelectPage::Handled`] is returned, `levels`, `values`, `batch`,
    /// and `self` have advanced by `consumed_rows` window rows (with only
    /// selected rows emitted into `self` and `batch`). When
    /// [`SelectPage::Fallback`] is returned, zero state was modified.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal page-level selective decode hook reusing chunk scratch"
    )]
    fn select_page<'a>(
        &mut self,
        _nullable: bool,
        _levels: &mut LevelDecoder<'_>,
        _values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _page: &PageCtx<'_>,
        _sel: &MaskSlice<'_>,
        _scratch: &mut BooleanBufferBuilder,
        _scratch_keys: &mut Vec<u32>,
        _batch: &mut Batch,
    ) -> Result<SelectPage> {
        Ok(SelectPage::Fallback)
    }

    /// Finishes a selective batch (e.g. compacting sparse byte-view buffers).
    fn finish_selected(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        self.finish(len, nulls)
    }
}

/// Outcome of [`Family::select_page`].
pub(super) enum SelectPage {
    /// Specialized scattered fast path consumed `consumed_rows` window rows.
    Handled { consumed_rows: usize },
    /// No specialized scattered fast path applies; zero rows were consumed.
    Fallback,
}

/// Control flow for emitting one selected dictionary value inside
/// [`select_dict_indices`].
pub(super) enum DictEmit {
    /// Emitted the value; continue scanning.
    Continue,
    /// Batch budget reached before emitting this value; stop before this row.
    Stop,
}

/// Shared 64-bit word-mask dictionary selection driver:
/// - Coalesces consecutive all-zero 64-bit mask words into one
///   [`HybridDecoder::skip`].
/// - For non-zero mask words, decodes validity, skips keys when all selected
///   rows in the word are null, otherwise unpacks at most 64 keys and invokes
///   `on_null` / `on_valid` only for selected rows.
/// - Rewinds `levels` and `indices` to the exact row if `on_valid` returns
///   [`DictEmit::Stop`].
#[expect(
    clippy::too_many_arguments,
    reason = "shared zero-allocation selective dictionary driver reusing caller scratch"
)]
pub(super) fn select_dict_indices(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BooleanBufferBuilder,
    scratch_keys: &mut Vec<u32>,
    batch: &mut Batch,
    mut emit: impl FnMut(Option<u32>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = sel.len();
    let mut pos = 0usize;
    while pos < total {
        let mut zero_rows = 0usize;
        while pos + zero_rows < total {
            let (w, width) = sel.word_at(pos + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += width;
        }
        if zero_rows > 0 {
            let valid = if nullable {
                levels.count_max(zero_rows)?
            } else {
                zero_rows
            };
            if valid > 0 {
                indices.skip(valid)?;
            }
            pos += zero_rows;
            if pos >= total {
                break;
            }
        }

        let (w, width) = sel.word_at(pos);
        debug_assert!(w != 0 && width > 0);
        let saved_levels = nullable.then(|| levels.clone());
        let v_word = if nullable {
            scratch.truncate(0);
            let nulls = levels.decode_validity(width, scratch)?;
            if nulls == 0 {
                low_bits(width as u32)
            } else if nulls == width {
                0
            } else {
                read_u64_le(scratch.as_slice(), 0) & low_bits(width as u32)
            }
        } else {
            low_bits(width as u32)
        };
        let valid = v_word.count_ones() as usize;
        let sel_valid = w & v_word;
        if sel_valid == 0 {
            if valid > 0 {
                indices.skip(valid)?;
            }
            let sel_count = w.count_ones() as usize;
            for _ in 0..sel_count {
                let _ = emit(None)?;
            }
            batch.null(sel_count);
            pos += width;
            continue;
        }

        let saved_indices = indices.clone();
        scratch_keys.clear();
        indices.decode_checked(valid, u32::MAX, scratch_keys)?;

        let mut bits = w;
        let mut out_valid_word = 0u64;
        let mut out_count = 0usize;
        let mut stopped_at: Option<(usize, usize)> = None;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if ((v_word >> bit) & 1) == 0 {
                let _ = emit(None)?;
                out_count += 1;
            } else {
                let dense_idx = (v_word & ((1u64 << bit) - 1)).count_ones() as usize;
                let key = scratch_keys[dense_idx];
                if key as usize >= dict_len {
                    return Err(ParquetError::General(format!(
                        "dictionary index {key} out of bounds for dictionary of length {dict_len}"
                    )));
                }
                match emit(Some(key))? {
                    DictEmit::Continue => {
                        out_valid_word |= 1u64 << out_count;
                        out_count += 1;
                    }
                    DictEmit::Stop => {
                        stopped_at = Some((bit, dense_idx));
                        break;
                    }
                }
            }
        }
        if out_count > 0 {
            batch.append_word(out_valid_word, out_count);
        }
        if let Some((stop_bit, stop_dense)) = stopped_at {
            if let Some(mut lv) = saved_levels {
                if stop_bit > 0 {
                    lv.skip(stop_bit)?;
                }
                *levels = lv;
            }
            *indices = saved_indices;
            if stop_dense > 0 {
                indices.skip(stop_dense)?;
            }
            return Ok(pos + stop_bit);
        }
        pos += width;
    }
    Ok(total)
}

/// The operations of a column chunk reader, whatever its family.
pub(super) trait ChunkDecode: Send {
    fn read(&mut self, n: usize) -> Result<ArrayRef>;
    /// Selectively reads `sel`, returning `(array_of_selected_rows_in_consumed_prefix, consumed_window_rows)`.
    fn read_selected(&mut self, sel: &WindowSelection) -> Result<(ArrayRef, usize)>;
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// Evaluates `IsNull` (`keep_nulls = true`) or `IsNotNull` (`keep_nulls = false`)
    /// on the next `n` rows without decoding values, advancing the cursor by
    /// the returned mask's length.
    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<BooleanBuffer>;
    /// Evaluates a predicate over the chunk's dictionary page on the next
    /// dictionary-encoded rows (up to `n`).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunk trait passing filter evaluation context without extra allocation"
    )]
    fn eval_dict_filter(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&ArrayRef) -> Result<BooleanBuffer>,
    ) -> Result<DictFilterOutcome>;
    fn rows_left(&self) -> u64;
    /// Returns and resets page-level counters accumulated since the last call.
    fn take_page_metrics(&mut self) -> PageMetrics;
    /// Appends additional sparse data pages to an open [`Pages::new_sparse`] reader.
    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>);
    /// Records pages omitted before reaching this reader.
    fn record_pages_skipped(&mut self, count: u64);
    /// The address of the body of the data page being read, if any.
    #[cfg(test)]
    fn page_address(&self) -> Option<usize>;
}

/// The data page being read.
///
/// The decoders borrow the page body from `buffer`, the last field: the
/// borrow is given the `'static` lifetime, which is sound because
/// - the bytes of a [`Buffer`] are on the heap, owned by an `Arc` inside it,
///   and never move or change while it lives; moving the `Buffer` (and this
///   struct) does not move them;
/// - `buffer` lives as long as the decoders, which are dropped before it
///   (field order), and are only ever replaced by clones of themselves
///   (taken for this same page) or together with the whole `DataPage`;
/// - no slice of the page leaves this struct: the families decode from it
///   into their own buffers, and their functions are generic over the
///   lifetime of [`Values`], so they cannot keep a borrow either.
struct DataPage<F: Family> {
    /// The definition levels (none, at maximum level 0).
    levels: LevelDecoder<'static>,
    values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
    /// The levels (rows: the column is flat) of the page not read yet.
    rows_left: usize,
    values_start: usize,
    id: u64,
    /// Non-null values whose definition levels were consumed by `eval_nulls`
    /// without advancing `values`; flushed before any value read or discarded
    /// for free when the page ends.
    deferred_value_skips: usize,
    buffer: Buffer,
}

/// Active page state for non-materializing filter fast paths (`eval_nulls` and
/// `eval_dict_filter`). Mutually exclusive with [`Chunk::page`]; promoted to
/// [`DataPage`] on demand via [`Chunk::materialize_fast_page`] if a caller
/// later reads values from the remainder of the page.
///
/// As in [`DataPage`], every `'static` decoder borrows from the `buffer` field
/// declared last in its variant.
enum FastPage {
    /// Page whose body has neither been checksummed nor decompressed.
    Header {
        header: DataHeader,
        rows_consumed: usize,
        rows_left: usize,
        /// Whether completing this page without decompressing should increment
        /// `pages_skipped`.
        count_as_skipped: bool,
    },
    /// Data Page v2 whose raw body was read (and checksummed if configured)
    /// without decompressing the value payload, decoding only its uncompressed
    /// definition levels.
    V2Levels {
        header: DataHeader,
        levels: LevelDecoder<'static>,
        rows_consumed: usize,
        rows_left: usize,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "owns backing page bytes borrowed by levels")
        )]
        buffer: Buffer,
    },
    /// Dictionary-encoded page decompressed into `buffer` with its levels and
    /// index stream ready, without decoding the family's own dictionary.
    DictKeys {
        header: DataHeader,
        levels: LevelDecoder<'static>,
        indices: HybridDecoder<'static>,
        rows_consumed: usize,
        rows_left: usize,
        values_consumed: usize,
        values_start: usize,
        buffer: Buffer,
    },
}

impl FastPage {
    fn header(&self) -> &DataHeader {
        match self {
            Self::Header { header, .. }
            | Self::V2Levels { header, .. }
            | Self::DictKeys { header, .. } => header,
        }
    }

    fn rows_left(&self) -> usize {
        match self {
            Self::Header { rows_left, .. }
            | Self::V2Levels { rows_left, .. }
            | Self::DictKeys { rows_left, .. } => *rows_left,
        }
    }
}

#[inline]
fn is_dict_encoding(code: EncodingCode) -> bool {
    matches!(
        code.known(),
        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
    )
}

/// Parses definition levels and value-section start offset from a decompressed
/// flat data page body.
fn decode_page_levels(
    header: &DataHeader,
    data: &'static [u8],
    nullable: bool,
) -> Result<(LevelDecoder<'static>, usize)> {
    let max_def = u8::from(nullable);
    match header.kind {
        DataKind::V1 {
            num_values,
            def_level_encoding,
            ..
        } => {
            let level_encoding = match max_def {
                0 => Encoding::RLE,
                _ => known(def_level_encoding)?,
            };
            let (levels, rest) =
                LevelDecoder::v1(level_encoding, data, max_def, num_values as usize)?;
            Ok((levels, data.len() - rest.len()))
        }
        DataKind::V2 {
            rep_levels_len,
            def_levels_len,
            ..
        } => {
            let (_, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
            Ok((LevelDecoder::rle(def, max_def)?, end))
        }
    }
}

/// Returns whether a data page has a constant nullability result (`Some(true)`
/// for all-null, `Some(false)` for all-non-null) known from header metadata
/// alone, without reading or decompressing the page body.
fn constant_page_nullability(nullable: bool, header: &DataHeader) -> Option<bool> {
    if !nullable {
        return Some(false);
    }
    match header.kind {
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows => Some(false),
        DataKind::V2 {
            num_nulls: Some(nn),
            num_values,
            ..
        } if nn == num_values && num_values as usize == header.rows => Some(true),
        _ => None,
    }
}

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) and can be bypassed without decompressing or CRC checks.
fn can_whole_page_skip(nullable: bool, header: &DataHeader, cache: &DictFilterCache) -> bool {
    if cache.match_count > 0 {
        return false;
    }
    if !cache.null_matches || !nullable {
        return true;
    }
    matches!(
        header.kind,
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows
    )
}

/// The 64 bits of `data` starting at bit `at`, zero-padded past the end.
#[inline]
fn read_bits_at(data: &[u8], at: usize) -> u64 {
    let (byte, shift) = (at / 8, at % 8);
    match shift {
        0 => read_u64_le(data, byte),
        s => (read_u64_le(data, byte) >> s) | (read_u64_le(data, byte + 8) << (64 - s)),
    }
}

/// Decodes `n` definition levels and appends `IsNull` (`keep_nulls = true`) or
/// `IsNotNull` (`keep_nulls = false`) bits to `out`, returning the count of
/// non-null (valid) rows consumed.
fn append_null_eval(
    levels: &mut LevelDecoder<'_>,
    n: usize,
    keep_nulls: bool,
    scratch: &mut BooleanBufferBuilder,
    out: &mut BooleanBufferBuilder,
) -> Result<usize> {
    scratch.truncate(0);
    let nulls = levels.decode_validity(n, scratch)?;
    let valid = n - nulls;
    if nulls == 0 {
        out.append_n(n, !keep_nulls);
    } else if valid == 0 {
        out.append_n(n, keep_nulls);
    } else if !keep_nulls {
        out.append_packed_range(0..n, scratch.as_slice());
    } else {
        let chunks = BitChunks::new(scratch.as_slice(), 0, n);
        for w in &chunks {
            out.append_word(!w, 64);
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            out.append_word(!chunks.remainder_bits() & low_bits(rem as u32), rem);
        }
    }
    Ok(valid)
}

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
const DICT_KEY_CHUNK: usize = 256;

/// Evaluates `count` non-null dictionary indices against `cache`, checking
/// bounds against `cache.dict_len` and appending `count` result bits to `out`.
fn eval_dense_keys(
    indices: &mut HybridDecoder<'_>,
    count: usize,
    cache: &DictFilterCache,
    scratch_keys: &mut Vec<u32>,
    out: &mut BooleanBufferBuilder,
) -> Result<()> {
    let mut left = count;
    let bit_width = indices.bit_width();
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(ParquetError::EOF(format!(
                "dictionary index stream ends before {count} values"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if value as usize >= cache.dict_len {
                    return Err(ParquetError::General(format!(
                        "dictionary index {value} out of bounds for dictionary of length {}",
                        cache.dict_len
                    )));
                }
                let matched = match cache.single_hit {
                    Some(needle) => value == needle,
                    None if cache.match_count == 0 => false,
                    None => cache.matches_key(value),
                };
                out.append_n(len, matched);
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                let mut pos = 0;
                while pos < len {
                    let chunk = (len - pos).min(DICT_KEY_CHUNK);
                    scratch_keys.clear();
                    unpack(bit_width, data, offset + pos, chunk, scratch_keys)?;
                    let max_key = scratch_keys.iter().copied().fold(0u32, u32::max);
                    if max_key as usize >= cache.dict_len {
                        return Err(ParquetError::General(format!(
                            "dictionary index {max_key} out of bounds for dictionary of length {}",
                            cache.dict_len
                        )));
                    }
                    if cache.match_count == 0 {
                        out.append_n(chunk, false);
                    } else if let Some(needle) = cache.single_hit {
                        for group in scratch_keys.chunks(64) {
                            let mut word = 0u64;
                            for (bit, &k) in group.iter().enumerate() {
                                word |= u64::from(k == needle) << bit;
                            }
                            out.append_word(word, group.len());
                        }
                    } else {
                        let mask = &cache.mask;
                        for group in scratch_keys.chunks(64) {
                            let mut word = 0u64;
                            for (bit, &k) in group.iter().enumerate() {
                                let i = k as usize;
                                let hit = (mask[i / 64] >> (i % 64)) & 1;
                                word |= hit << bit;
                            }
                            out.append_word(word, group.len());
                        }
                    }
                    pos += chunk;
                }
                left -= len;
            }
        }
    }
    Ok(())
}

/// Evaluates `n` rows of dictionary indices combined with definition levels,
/// returning the number of non-null indices consumed from `indices`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
fn eval_dict_keys(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    indices: &mut HybridDecoder<'_>,
    n: usize,
    cache: &DictFilterCache,
    scratch_validity: &mut BooleanBufferBuilder,
    scratch_keys: &mut Vec<u32>,
    scratch_dense: &mut BooleanBufferBuilder,
    out: &mut BooleanBufferBuilder,
) -> Result<usize> {
    if !nullable {
        eval_dense_keys(indices, n, cache, scratch_keys, out)?;
        return Ok(n);
    }
    let m = levels.skip_max_runs(n)?;
    if m > 0 {
        eval_dense_keys(indices, m, cache, scratch_keys, out)?;
    }
    let rem = n - m;
    if rem == 0 {
        return Ok(m);
    }
    scratch_validity.truncate(0);
    let nulls = levels.decode_validity(rem, scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        eval_dense_keys(indices, rem, cache, scratch_keys, out)?;
        return Ok(m + rem);
    }
    if valid == 0 {
        out.append_n(rem, cache.null_matches);
        return Ok(m);
    }
    scratch_dense.truncate(0);
    eval_dense_keys(indices, valid, cache, scratch_keys, scratch_dense)?;
    let dense_bytes = scratch_dense.as_slice();
    let chunks = BitChunks::new(scratch_validity.as_slice(), 0, rem);
    let words = chunks.iter().map(|w| (w, 64)).chain(std::iter::once((
        chunks.remainder_bits(),
        chunks.remainder_len(),
    )));
    let mut dense_pos = 0usize;
    for (v_word, width) in words {
        if width == 0 {
            continue;
        }
        let ones = v_word.count_ones() as usize;
        if ones == width {
            out.append_word(
                read_bits_at(dense_bytes, dense_pos) & low_bits(width as u32),
                width,
            );
        } else if ones == 0 {
            out.append_n(width, cache.null_matches);
        } else {
            let mut dense_bits = read_bits_at(dense_bytes, dense_pos);
            let mut deposited = 0u64;
            let mut avail = v_word;
            while avail != 0 {
                let tz = avail.trailing_zeros();
                deposited |= (dense_bits & 1) << tz;
                dense_bits >>= 1;
                avail &= avail - 1;
            }
            if cache.null_matches {
                deposited |= (!v_word) & low_bits(width as u32);
            }
            out.append_word(deposited, width);
        }
        dense_pos += ones;
    }
    debug_assert_eq!(dense_pos, valid);
    Ok(m + valid)
}

/// The validity of the batch being built, made only once a null comes.
#[derive(Default)]
pub(super) struct Batch {
    validity: Option<BooleanBufferBuilder>,
    nulls: usize,
    len: usize,
    capacity: usize,
}

impl Batch {
    fn validity(&mut self) -> &mut BooleanBufferBuilder {
        let (len, capacity) = (self.len, self.capacity);
        self.validity.get_or_insert_with(|| {
            let mut b = BooleanBufferBuilder::new(capacity.max(len));
            b.append_n(len, true);
            b
        })
    }

    /// The slots of the batch so far.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn valid(&mut self, n: usize) {
        if let Some(v) = &mut self.validity {
            v.append_n(n, true);
        }
        self.len += n;
    }

    pub(super) fn null(&mut self, n: usize) {
        self.validity().append_n(n, false);
        self.nulls += n;
        self.len += n;
    }

    /// Appends `width` validity bits packed in the low bits of `word`.
    #[inline]
    pub(super) fn append_word(&mut self, word: u64, width: usize) {
        if width == 0 {
            return;
        }
        let ones = (word & low_bits(width as u32)).count_ones() as usize;
        if ones == width {
            self.valid(width);
        } else if ones == 0 {
            self.null(width);
        } else {
            self.validity()
                .append_word(word & low_bits(width as u32), width);
            self.nulls += width - ones;
            self.len += width;
        }
    }

    /// Appends one validity bit (`true` = valid, `false` = null).
    #[inline]
    pub(super) fn push_valid(&mut self, valid: bool) {
        if valid {
            self.valid(1);
        } else {
            self.null(1);
        }
    }

    /// Appends the first `rows` bits of `bits`, of which `valid` are set.
    pub(super) fn bits(&mut self, bits: &[u8], rows: usize, valid: usize) {
        if valid == rows {
            self.valid(rows);
            return;
        }
        self.validity().append_packed_range(0..rows, bits);
        self.nulls += rows - valid;
        self.len += rows;
    }

    /// Reserves room for the validity of `n` more slots, if the batch has
    /// a validity yet, or an error.
    pub(super) fn reserve(&mut self, n: usize) -> Result<()> {
        let Some(b) = &mut self.validity else {
            return Ok(());
        };
        let need = b.len().checked_add(n);
        if need.is_some_and(|need| need <= b.capacity()) {
            return Ok(());
        }
        // The builder has no fallible reserve: grow its buffer instead
        let len = b.len();
        let buffer = std::mem::replace(b, BooleanBufferBuilder::new(0)).finish();
        let mut buffer = buffer
            .into_inner()
            .into_mutable()
            .unwrap_or_else(|shared| MutableBuffer::from(shared.as_slice().to_vec()));
        let bytes = need.map(|need| need.div_ceil(8).saturating_sub(buffer.len()));
        let r = match bytes {
            Some(bytes) => buffer.try_reserve(bytes).map_err(|e| e.to_string()),
            None => Err("overflow".to_string()),
        };
        *b = BooleanBufferBuilder::new_from_buffer(buffer, len);
        r.map_err(|e| ParquetError::General(format!("cannot allocate {n} validity bits: {e}")))
    }

    pub(super) fn take(&mut self) -> (usize, Option<NullBuffer>) {
        let len = std::mem::take(&mut self.len);
        let nulls = std::mem::take(&mut self.nulls);
        let validity = self.validity.take().map(|mut b| {
            let b = b.finish();
            debug_assert_eq!(b.len(), len);
            debug_assert_eq!(b.len() - b.count_set_bits(), nulls);
            // SAFETY: `nulls` counts the unset bits appended to the builder
            unsafe { NullBuffer::new_unchecked(b, nulls) }
        });
        (len, validity)
    }
}

/// The most rows a read reserves room for before decoding them.
pub(super) const MAX_RESERVE: usize = 1 << 16;

/// The reader of a flat column chunk whose values `F` decodes.
pub(super) struct Chunk<F: Family> {
    pages: Pages,
    family: F,
    /// Whether the maximum definition level is 1 (else 0).
    nullable: bool,
    /// Decoded when a dictionary-encoded page is first loaded (pages that
    /// are only skipped whole do not need it).
    dictionary: Dictionary<F::Dict>,
    page: Option<DataPage<F>>,
    /// Active non-materialized page state for `eval_nulls` / `eval_dict_filter`.
    /// Mutually exclusive with `page`.
    fast_page: Option<FastPage>,
    next_id: u64,
    /// The validity of the levels being decoded, reused.
    scratch: BooleanBufferBuilder,
    /// Scratch buffer for unpacked dictionary indices during key evaluation.
    scratch_keys: Vec<u32>,
    /// Scratch buffer for dense dictionary evaluation results on nullable pages.
    scratch_dense: BooleanBufferBuilder,
    batch: Batch,
    /// The rows of the chunk not read or skipped yet, per the footer.
    rows_left: u64,
    /// Current row-group-local row cursor (`0..num_rows`), used to jump over
    /// omitted pages when reading from an indexed or sparse [`Pages`] source.
    cursor_row: u64,
    /// Next data page peeked during a sparse gap skip whose `first_row_index`
    /// lies past the skip target.
    stashed: Option<DataHeader>,
}

impl<F: Family> Chunk<F> {
    pub(super) fn new(pages: Pages, rows: u64, nullable: bool, family: F) -> Self {
        Self {
            pages,
            family,
            nullable,
            dictionary: Dictionary::new(),
            page: None,
            fast_page: None,
            next_id: 0,
            scratch: BooleanBufferBuilder::new(0),
            scratch_keys: Vec::new(),
            scratch_dense: BooleanBufferBuilder::new(0),
            batch: Batch::default(),
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
        }
    }

    /// The header of the next data page (returning any stashed header first).
    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(&mut self.pages, &mut self.dictionary)
    }

    /// Flushes any non-null value skips deferred by `eval_nulls` on the active
    /// [`DataPage`].
    fn flush_deferred_value_skips(&mut self) -> Result<()> {
        if let Some(page) = self.page.as_mut()
            && page.deferred_value_skips > 0
        {
            let skip = std::mem::take(&mut page.deferred_value_skips);
            self.family.skip(&mut page.values, skip)?;
        }
        Ok(())
    }

    /// Promotes any active [`FastPage`] into `self.page` positioned at the
    /// exact row cursor, reusing an already-decompressed `DictKeysOnly` buffer
    /// without re-decompressing it.
    fn materialize_fast_page(&mut self) -> Result<()> {
        let Some(fp) = self.fast_page.take() else {
            return Ok(());
        };
        match fp {
            FastPage::Header {
                header,
                rows_consumed,
                rows_left,
                count_as_skipped,
            } => {
                if rows_left == 0 {
                    if count_as_skipped {
                        self.pages.record_page_skipped();
                    }
                    return Ok(());
                }
                self.load(&header)?;
                if rows_consumed > 0 {
                    let page = self.page.as_mut().expect("load sets page");
                    let dense = if self.nullable {
                        page.levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        self.family.skip(&mut page.values, dense)?;
                    }
                    page.rows_left = rows_left;
                }
            }
            FastPage::V2Levels {
                header,
                rows_consumed,
                rows_left,
                ..
            } => {
                if rows_left == 0 {
                    return Ok(());
                }
                self.load(&header)?;
                if rows_consumed > 0 {
                    let page = self.page.as_mut().expect("load sets page");
                    let dense = if self.nullable {
                        page.levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        self.family.skip(&mut page.values, dense)?;
                    }
                    page.rows_left = rows_left;
                }
            }
            FastPage::DictKeys {
                header,
                levels,
                indices,
                rows_left,
                values_consumed,
                values_start,
                buffer,
                ..
            } => {
                if rows_left == 0 {
                    return Ok(());
                }
                // SAFETY: `buffer` moves directly into `DataPage.buffer` below,
                // keeping its heap bytes pinned for `levels` and `values`.
                let data: &'static [u8] =
                    unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
                let section = rest(data, values_start);
                let mut values = values_of(
                    &self.family,
                    header.encoding,
                    section,
                    &mut self.dictionary,
                    &mut self.pages,
                )?;
                if let Some(val_indices) = F::dictionary_indices_mut(&mut values) {
                    *val_indices = indices;
                } else if values_consumed > 0 {
                    self.family.skip(&mut values, values_consumed)?;
                }
                let id = self.next_id;
                self.next_id += 1;
                self.page = Some(DataPage {
                    levels,
                    values,
                    rows_left,
                    values_start,
                    id,
                    deferred_value_skips: 0,
                    buffer,
                });
            }
        }
        Ok(())
    }

    /// Loads a dictionary-encoded data page into [`FastPage::DictKeys`]
    /// without decoding the family's own dictionary representation.
    fn load_dict_keys_only(&mut self, header: DataHeader, rows_consumed: usize) -> Result<()> {
        debug_assert!(self.page.is_none() && self.fast_page.is_none());
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: `buffer` moves into `FastPage::DictKeys.buffer` (last
        // field), keeping its heap bytes pinned while `levels` and `indices`
        // borrow it.
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (mut levels, values_start) = decode_page_levels(&header, data, self.nullable)?;
        let section = rest(data, values_start);
        let mut indices = HybridDecoder::dictionary_indices(section)?;
        let values_consumed = if rows_consumed > 0 {
            let dense = if self.nullable {
                levels.count_max(rows_consumed)?
            } else {
                rows_consumed
            };
            if dense > 0 {
                indices.skip(dense)?;
            }
            dense
        } else {
            0
        };
        let rows_left = header.rows.saturating_sub(rows_consumed);
        self.fast_page = Some(FastPage::DictKeys {
            header,
            levels,
            indices,
            rows_consumed,
            rows_left,
            values_consumed,
            values_start,
            buffer,
        });
        Ok(())
    }

    /// Loads a Data Page v2's uncompressed definition levels into
    /// [`FastPage::V2Levels`] without decompressing its value payload.
    fn load_v2_levels_only(
        &mut self,
        header: DataHeader,
        rep_levels_len: usize,
        def_levels_len: usize,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none() && self.fast_page.is_none());
        let buffer = self.pages.v2_raw_body(&header.body)?;
        // SAFETY: `buffer` moves into `FastPage::V2Levels.buffer` (last
        // field), keeping its heap bytes pinned while `levels` borrows it.
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (_, def, _) = v2_levels(data, rep_levels_len, def_levels_len)?;
        let mut levels = LevelDecoder::rle(def, u8::from(self.nullable))?;
        if rows_consumed > 0 && self.nullable {
            levels.skip(rows_consumed)?;
        }
        let rows_left = header.rows.saturating_sub(rows_consumed);
        self.fast_page = Some(FastPage::V2Levels {
            header,
            levels,
            rows_consumed,
            rows_left,
            buffer,
        });
        Ok(())
    }

    /// Looks up or computes the [`DictFilterCache`] for `key` on this chunk's
    /// dictionary page, enforcing `dict_budget_bytes`, the large-dictionary /
    /// small-selection guard, and non-lossy dictionary decoding.
    fn get_or_eval_dict_filter(
        &mut self,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&ArrayRef) -> Result<BooleanBuffer>,
    ) -> Result<Option<Arc<DictFilterCache>>> {
        if self.dictionary.eval_disabled {
            return Ok(None);
        }
        if let Some(eval_state) = &self.dictionary.eval
            && let Some(cached) = eval_state.cache.get(key)
        {
            return Ok(Some(Arc::clone(cached)));
        }

        if self.dictionary.eval.is_none() {
            let Some(header) = self.dictionary.pending.as_ref() else {
                return Ok(None);
            };
            if !matches!(
                known(header.encoding)?,
                Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
            ) {
                return Ok(None);
            }
            let dict_len = header.num_values as usize;
            if dict_len >= 20_000 && active_rows <= 1024 {
                return Ok(None);
            }
            let decompressed_size = self.pages.decompressed_size(&header.body);
            let keep_body = self.dictionary.decoded.is_none();
            let min_body_bytes = if keep_body {
                decompressed_size.unwrap_or(0)
            } else {
                0
            };
            if min_body_bytes.saturating_add(DictFilterCache::entry_bytes(dict_len))
                > dict_budget_bytes
            {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            }

            // Leave the pending header in place until ordinary decode can use
            // it, including when this attempt rejects the opened body.
            let body = self.pages.dictionary_eval_body(&header.body)?;
            let Some((array, None)) = self.family.dictionary_array(&body, dict_len)? else {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            };
            // View arrays can share the dictionary body. Count a decompressed
            // allocation once, and never charge a slice of the existing input.
            let shares_body = array.to_data().buffers().iter().any(|b| b.ptr_eq(&body));
            let mut array_bytes = array.get_array_memory_size();
            if shares_body && decompressed_size.is_none() {
                array_bytes = array_bytes.saturating_sub(body.capacity());
            }
            let body_bytes = if keep_body && !shares_body && decompressed_size.is_some() {
                body.capacity()
            } else {
                0
            };
            let state = DictEvalState {
                body: keep_body.then_some(body),
                len: dict_len,
                array,
                array_bytes,
                body_bytes,
                cache: HashMap::new(),
            };
            if state.bytes_with_next_entry() > dict_budget_bytes {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            }
            self.dictionary.eval = Some(state);
        }

        let Some(eval_state) = self.dictionary.eval.as_mut() else {
            return Ok(None);
        };
        if eval_state.len >= 20_000 && active_rows <= 1024 {
            return Ok(None);
        }
        if eval_state.bytes_with_next_entry() > dict_budget_bytes {
            return Ok(None);
        }
        let arr = &eval_state.array;
        let buf = if arr.is_empty() {
            BooleanBuffer::new_unset(0)
        } else {
            eval(arr)?
        };
        debug_assert_eq!(buf.len(), arr.len());
        let entry = Arc::new(DictFilterCache::from_mask(&buf, null_matches));
        eval_state.cache.insert(key.clone(), Arc::clone(&entry));
        Ok(Some(entry))
    }

    /// Makes the data page `header` the current page.
    fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
        self.fast_page = None;
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: see `DataPage`: `buffer` moves into the `DataPage` that
        // holds every decoder built from `data`
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (levels, values_start) = decode_page_levels(header, data, self.nullable)?;

        let section = rest(data, values_start);
        let values = values_of(
            &self.family,
            header.encoding,
            section,
            &mut self.dictionary,
            &mut self.pages,
        )?;

        let id = self.next_id;
        self.next_id += 1;
        self.page = Some(DataPage {
            levels,
            values,
            rows_left: header.rows,
            values_start,
            id,
            deferred_value_skips: 0,
            buffer,
        });
        Ok(())
    }

    /// Reads `want` rows, at most those left in the current page, and
    /// returns how many it read: fewer only if offsets would overflow or
    /// the batch reached its cap on value bytes.
    fn read_page(&mut self, want: usize) -> Result<usize> {
        let Self {
            page,
            family,
            scratch,
            batch,
            nullable,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(0);
        };
        let mut ctx = PageCtx {
            buffer: &page.buffer,
            values_start: page.values_start,
            id: page.id,
            rows_left: page.rows_left,
        };

        if !*nullable {
            let t = family.dense(&mut page.values, &ctx, want)?;
            page.rows_left -= t;
            batch.valid(t);
            return Ok(t);
        }

        // Rows in RLE runs of valid levels need no validity: they decode
        // as a page without nulls
        let saved = page.levels.clone();
        let m = page.levels.skip_max_runs(want)?;
        let mut done = 0;
        if m > 0 {
            let t = family.dense(&mut page.values, &ctx, m)?;
            page.rows_left -= t;
            batch.valid(t);
            done = t;
            if t < m {
                page.levels = saved;
                page.levels.skip(t)?;
                return Ok(done);
            }
        }

        let rest = want - m;
        if rest == 0 {
            return Ok(done);
        }

        ctx.rows_left = page.rows_left;
        let saved = page.levels.clone();
        scratch.truncate(0);
        let nulls = page.levels.decode_validity(rest, scratch)?;
        let valid = rest - nulls;
        let rows = if nulls == 0 {
            family.dense(&mut page.values, &ctx, rest)?
        } else if valid == 0 {
            family.nulls(rest)?;
            rest
        } else {
            let slots = Slots {
                bits: scratch.as_slice(),
                len: rest,
                valid,
            };
            family.spaced(&mut page.values, &ctx, &slots)?
        };

        if rows < rest {
            page.levels = saved;
            page.levels.skip(rows)?;
        }
        if nulls == 0 {
            batch.valid(rows);
        } else if valid == 0 {
            batch.null(rows);
        } else {
            let bits = scratch.as_slice();
            let valid = match rows == rest {
                true => valid,
                false => UnalignedBitChunk::new(bits, 0, rows).count_ones(),
            };
            batch.bits(bits, rows, valid);
        }
        page.rows_left -= rows;
        Ok(done + rows)
    }

    fn read_rows(&mut self, n: usize) -> Result<ArrayRef> {
        self.read_rows_with(n, false)
    }

    fn read_rows_with(&mut self, n: usize, compact_views: bool) -> Result<ArrayRef> {
        let n = n
            .min(usize::try_from(self.rows_left).unwrap_or(usize::MAX))
            .min(self.family.max_rows());
        // The rows left are a claim of the footer: beyond a batch of a
        // usual size, the buffers grow with the rows the pages hold
        let reserve = n.min(MAX_RESERVE);
        self.family.reserve(reserve)?;
        self.batch.capacity = reserve;
        let mut done = 0;
        while done < n {
            if self.fast_page.is_some() {
                self.materialize_fast_page()?;
            }
            self.flush_deferred_value_skips()?;
            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
                match self.next_data_page()? {
                    Some(header) => {
                        if let Some(loc) = header.location
                            && loc.first_row_index != self.cursor_row
                        {
                            return Err(ParquetError::General(format!(
                                "sparse page {} starts at row {}, expected row {}",
                                loc.page_ordinal, loc.first_row_index, self.cursor_row
                            )));
                        }
                        self.load(&header)?;
                    }
                    None => break,
                }
                continue;
            }

            let want = (n - done).min(page_rows);
            let got = self.read_page(want)?;
            done += got;
            self.cursor_row += got as u64;
            if got < want {
                break;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        self.rows_left -= done as u64;
        let (len, nulls) = self.batch.take();
        debug_assert_eq!(len, done);
        if compact_views {
            self.family.finish_selected(len, nulls)
        } else {
            self.family.finish(len, nulls)
        }
    }

    fn read_selected_rows(&mut self, sel: &WindowSelection) -> Result<(ArrayRef, usize)> {
        match sel {
            WindowSelection::All(n) => {
                let arr = self.read_rows_with(*n, true)?;
                let consumed = arr.len();
                return Ok((arr, consumed));
            }
            WindowSelection::None(n) => {
                let skipped = self.skip_rows(*n)?;
                let arr = self.family.finish(0, None)?;
                return Ok((arr, skipped));
            }
            WindowSelection::Mask { .. } => {}
        }

        let avail = usize::try_from(self.rows_left).unwrap_or(usize::MAX);
        let mut total = sel.len().min(avail);
        if total == 0 {
            return Ok((self.family.finish(0, None)?, 0));
        }

        let mut full_mask = sel
            .as_mask_slice()
            .expect("Mask variant")
            .subslice(0, total);
        if full_mask.is_empty() {
            let skipped = self.skip_rows(total)?;
            return Ok((self.family.finish(0, None)?, skipped));
        }

        let max_rows = self.family.max_rows();
        if full_mask.selected() > max_rows {
            total = full_mask.prefix_for_selected(max_rows);
            full_mask = full_mask.subslice(0, total);
        }

        let reserve = full_mask.selected().min(MAX_RESERVE);
        self.family.reserve(reserve)?;
        self.batch.capacity = reserve;

        if sel.avg_run_len() >= 32.0 {
            return self.read_selected_clustered(sel, total);
        }
        self.read_selected_scattered(full_mask, total)
    }

    /// Clustered selective decode (`avg_run >= 32`): skips unselected gaps via
    /// [`Self::skip_rows`] and decodes selected runs directly via
    /// [`Self::read_page`], stopping immediately on any short read.
    fn read_selected_clustered(
        &mut self,
        sel: &WindowSelection,
        total: usize,
    ) -> Result<(ArrayRef, usize)> {
        let mut consumed = 0usize;
        let mut short_read = false;

        'runs: for run in sel.iter_runs() {
            let run_start = run.start.min(total);
            let run_end = run.end.min(total);
            if run_start >= run_end {
                break;
            }
            if run_start > consumed {
                let gap = run_start - consumed;
                let skipped = self.skip_rows(gap)?;
                consumed += skipped;
                if skipped < gap {
                    short_read = true;
                    break;
                }
            }
            let mut run_done = 0usize;
            let run_len = run_end - run_start;
            while run_done < run_len {
                if self.fast_page.is_some() {
                    self.materialize_fast_page()?;
                }
                self.flush_deferred_value_skips()?;
                let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
                if page_rows == 0 {
                    self.page = None;
                    match self.next_data_page()? {
                        Some(header) => {
                            if let Some(loc) = header.location
                                && loc.first_row_index != self.cursor_row
                            {
                                return Err(ParquetError::General(format!(
                                    "sparse page {} starts at row {}, expected row {}",
                                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                                )));
                            }
                            if header.rows == 0 {
                                continue;
                            }
                            self.load(&header)?;
                        }
                        None => {
                            short_read = true;
                            break 'runs;
                        }
                    }
                    continue;
                }
                let want = (run_len - run_done).min(page_rows);
                let got = self.read_page(want)?;
                run_done += got;
                consumed += got;
                self.cursor_row += got as u64;
                self.rows_left -= got as u64;
                if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                    self.page = None;
                }
                if got < want {
                    short_read = true;
                    break 'runs;
                }
            }
        }

        if !short_read && consumed < total {
            let trail = total - consumed;
            let skipped = self.skip_rows(trail)?;
            consumed += skipped;
        }

        if consumed == 0 && total > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        let (len, nulls) = self.batch.take();
        let arr = self.family.finish_selected(len, nulls)?;
        Ok((arr, consumed))
    }

    /// Scattered selective decode (`avg_run < 32`): skips whole unselected
    /// pages without decompression, invokes encoding-specialized
    /// [`Family::select_page`] fast paths, and falls back per-page to trimmed
    /// [`Self::read_page`] + [`compact_array`] for other encodings.
    fn read_selected_scattered(
        &mut self,
        full_mask: MaskSlice<'_>,
        total: usize,
    ) -> Result<(ArrayRef, usize)> {
        let mut consumed = 0usize;

        while consumed < total {
            if let Some(fp) = &self.fast_page {
                let fp_left = fp.rows_left();
                if fp_left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let span = fp_left.min(total - consumed);
                if full_mask.subslice(consumed, span).is_empty() {
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    if s < span {
                        break;
                    }
                    continue;
                }
                self.materialize_fast_page()?;
            }

            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse()
                        && full_mask.subslice(consumed, total - consumed).is_empty()
                    {
                        let s = self.skip_rows(total - consumed)?;
                        consumed += s;
                    }
                    break;
                };
                if let Some(loc) = header.location {
                    if loc.first_row_index > self.cursor_row {
                        let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                            .unwrap_or(usize::MAX);
                        let gap_in_win = gap.min(total - consumed);
                        if !full_mask.subslice(consumed, gap_in_win).is_empty() {
                            return Err(ParquetError::General(format!(
                                "sparse page {} starts at row {}, expected row {}",
                                loc.page_ordinal, loc.first_row_index, self.cursor_row
                            )));
                        }
                        self.stashed = Some(header);
                        let s = self.skip_rows(gap_in_win)?;
                        consumed += s;
                        if s < gap_in_win {
                            break;
                        }
                        continue;
                    } else if loc.first_row_index < self.cursor_row {
                        return Err(ParquetError::General(format!(
                            "sparse page {} starts at row {}, expected row {}",
                            loc.page_ordinal, loc.first_row_index, self.cursor_row
                        )));
                    }
                }
                if header.rows == 0 {
                    continue;
                }
                let span = header.rows.min(total - consumed);
                let page_mask = full_mask.subslice(consumed, span);
                if page_mask.is_empty() && header.rows <= total - consumed {
                    consumed += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.rows_left -= header.rows as u64;
                    self.pages.record_page_skipped();
                    continue;
                }
                if page_mask.is_empty() {
                    self.stashed = Some(header);
                    let s = self.skip_rows(span)?;
                    consumed += s;
                    break;
                }
                self.load(&header)?;
                continue;
            }

            let span = page_rows.min(total - consumed);
            let page_mask = full_mask.subslice(consumed, span);
            if page_mask.is_empty() {
                let s = self.skip_rows(span)?;
                consumed += s;
                if s < span {
                    break;
                }
                continue;
            }

            self.flush_deferred_value_skips()?;
            let outcome = {
                let Self {
                    page,
                    family,
                    scratch,
                    scratch_keys,
                    batch,
                    nullable,
                    ..
                } = self;
                let page = page.as_mut().expect("loaded above");
                let ctx = PageCtx {
                    buffer: &page.buffer,
                    values_start: page.values_start,
                    id: page.id,
                    rows_left: page.rows_left,
                };
                family.select_page(
                    *nullable,
                    &mut page.levels,
                    &mut page.values,
                    &ctx,
                    &page_mask,
                    scratch,
                    scratch_keys,
                    batch,
                )?
            };

            match outcome {
                SelectPage::Handled { consumed_rows } => {
                    if consumed_rows > 0 {
                        let page = self.page.as_mut().expect("loaded above");
                        page.rows_left -= consumed_rows;
                        consumed += consumed_rows;
                        self.cursor_row += consumed_rows as u64;
                        self.rows_left -= consumed_rows as u64;
                        if page.rows_left == 0 {
                            self.page = None;
                        }
                    }
                    if consumed_rows < span {
                        break;
                    }
                }
                SelectPage::Fallback => {
                    // If earlier pages already populated `self.batch`, end the
                    // batch at this page boundary as a short read.
                    if self.batch.len() > 0 {
                        break;
                    }
                    let bounds = page_mask.selected_bounds().expect("non-empty page_mask");
                    if bounds.start > 0 {
                        let s = self.skip_rows(bounds.start)?;
                        consumed += s;
                        if s < bounds.start {
                            break;
                        }
                    }
                    let active_len = bounds.end - bounds.start;
                    let got = self.read_page(active_len)?;
                    consumed += got;
                    self.cursor_row += got as u64;
                    self.rows_left -= got as u64;
                    if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                        self.page = None;
                    }
                    let (raw_len, nulls) = self.batch.take();
                    debug_assert_eq!(raw_len, got);
                    let raw_arr = self.family.finish(raw_len, nulls)?;
                    let active_sel = page_mask.subslice(bounds.start, got).to_window_selection();
                    let compacted = compact_array(&raw_arr, &active_sel)?;
                    if got == active_len {
                        let trail = span - bounds.end;
                        if trail > 0 {
                            let s = self.skip_rows(trail)?;
                            consumed += s;
                        }
                    }
                    return Ok((compacted, consumed));
                }
            }
        }

        if consumed == 0 && total > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        let (len, nulls) = self.batch.take();
        let arr = self.family.finish_selected(len, nulls)?;
        Ok((arr, consumed))
    }

    fn skip_rows(&mut self, n: usize) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if let Some(fp) = self.fast_page.as_mut() {
                let left = fp.rows_left();
                if left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let k = (n - done).min(left);
                match fp {
                    FastPage::Header {
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                        ..
                    } => {
                        *rows_consumed += k;
                        *rows_left -= k;
                        let finished = *rows_left == 0;
                        let record = *count_as_skipped;
                        if finished {
                            if record {
                                self.pages.record_page_skipped();
                            }
                            self.fast_page = None;
                        }
                    }
                    FastPage::V2Levels {
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        if k == *rows_left {
                            self.fast_page = None;
                        } else {
                            if self.nullable {
                                levels.skip(k)?;
                            }
                            *rows_consumed += k;
                            *rows_left -= k;
                        }
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => {
                        if k == *rows_left {
                            self.fast_page = None;
                        } else {
                            let dense = if self.nullable {
                                levels.count_max(k)?
                            } else {
                                k
                            };
                            if dense > 0 {
                                indices.skip(dense)?;
                            }
                            *rows_consumed += k;
                            *rows_left -= k;
                            *values_consumed += dense;
                        }
                    }
                }
                done += k;
                self.cursor_row += k as u64;
                continue;
            }

            let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
            if page_rows == 0 {
                self.page = None;
                let Some(header) = self.next_data_page()? else {
                    if self.pages.is_sparse() {
                        let rem = n - done;
                        done += rem;
                        self.cursor_row += rem as u64;
                    }
                    break;
                };
                if let Some(loc) = header.location
                    && loc.first_row_index > self.cursor_row
                {
                    let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                        .unwrap_or(usize::MAX);
                    let rem = n - done;
                    if gap >= rem {
                        self.stashed = Some(header);
                        done += rem;
                        self.cursor_row += rem as u64;
                        break;
                    }
                    done += gap;
                    self.cursor_row = loc.first_row_index;
                }
                // A page entirely skipped is not decompressed
                if header.rows <= n - done {
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.load(&header)?;
                }
                continue;
            }

            let k = (n - done).min(page_rows);
            self.flush_deferred_value_skips()?;
            let Some(page) = self.page.as_mut() else {
                break;
            };
            let dense = match self.nullable {
                true => page.levels.count_max(k)?,
                false => k,
            };
            if dense > 0 {
                self.family.skip(&mut page.values, dense)?;
            }
            page.rows_left -= k;
            done += k;
            self.cursor_row += k as u64;
        }

        self.rows_left -= done as u64;
        Ok(done)
    }

    fn eval_nulls_rows(&mut self, n: usize, keep_nulls: bool) -> Result<BooleanBuffer> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut out = BooleanBufferBuilder::new(n);
        let mut done = 0usize;
        while done < n {
            if let Some(fp) = self.fast_page.as_mut() {
                if fp.rows_left() == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                match fp {
                    FastPage::Header {
                        header,
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                    } => {
                        if let Some(all_null) = constant_page_nullability(self.nullable, header) {
                            let bit = if all_null { keep_nulls } else { !keep_nulls };
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, bit);
                            *rows_consumed += k;
                            *rows_left -= k;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                let record = *count_as_skipped;
                                self.fast_page = None;
                                if record {
                                    self.pages.record_page_skipped();
                                }
                            }
                            continue;
                        }
                        // Mixed-null page entered via a prior dict skip: promote
                        // to V2LevelsOnly (no value decompression) or full DataPage.
                        let Some(FastPage::Header {
                            header,
                            rows_consumed,
                            rows_left,
                            ..
                        }) = self.fast_page.take()
                        else {
                            unreachable!()
                        };
                        if let DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            ..
                        } = header.kind
                        {
                            self.load_v2_levels_only(
                                header,
                                rep_levels_len,
                                def_levels_len,
                                rows_consumed,
                            )?;
                        } else {
                            self.fast_page = Some(FastPage::Header {
                                header,
                                rows_consumed,
                                rows_left,
                                count_as_skipped: false,
                            });
                            self.materialize_fast_page()?;
                        }
                        continue;
                    }
                    FastPage::V2Levels {
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        let k = (n - done).min(*rows_left);
                        if !self.nullable {
                            out.append_n(k, !keep_nulls);
                        } else {
                            append_null_eval(levels, k, keep_nulls, &mut self.scratch, &mut out)?;
                        }
                        *rows_consumed += k;
                        *rows_left -= k;
                        done += k;
                        self.cursor_row += k as u64;
                        if *rows_left == 0 {
                            self.fast_page = None;
                        }
                        continue;
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => {
                        let k = (n - done).min(*rows_left);
                        let valid = if !self.nullable {
                            out.append_n(k, !keep_nulls);
                            k
                        } else {
                            append_null_eval(levels, k, keep_nulls, &mut self.scratch, &mut out)?
                        };
                        if k < *rows_left && valid > 0 {
                            indices.skip(valid)?;
                        }
                        *rows_consumed += k;
                        *rows_left -= k;
                        *values_consumed += valid;
                        done += k;
                        self.cursor_row += k as u64;
                        if *rows_left == 0 {
                            self.fast_page = None;
                        }
                        continue;
                    }
                }
            }

            if let Some(page) = self.page.as_mut() {
                if page.rows_left == 0 {
                    self.page = None;
                    continue;
                }
                let k = (n - done).min(page.rows_left);
                let valid = if !self.nullable {
                    out.append_n(k, !keep_nulls);
                    k
                } else {
                    append_null_eval(&mut page.levels, k, keep_nulls, &mut self.scratch, &mut out)?
                };
                page.deferred_value_skips += valid;
                page.rows_left -= k;
                done += k;
                self.cursor_row += k as u64;
                if page.rows_left == 0 {
                    self.page = None;
                }
                continue;
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            if let Some(all_null) = constant_page_nullability(self.nullable, &header) {
                let bit = if all_null { keep_nulls } else { !keep_nulls };
                if header.rows <= n - done {
                    out.append_n(header.rows, bit);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.fast_page = Some(FastPage::Header {
                        rows_left: header.rows,
                        header,
                        rows_consumed: 0,
                        count_as_skipped: true,
                    });
                }
            } else if let DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } = header.kind
            {
                self.load_v2_levels_only(header, rep_levels_len, def_levels_len, 0)?;
            } else {
                self.load(&header)?;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        self.rows_left -= done as u64;
        Ok(out.finish())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunk method carrying filter context without extra allocation"
    )]
    fn eval_dict_filter_rows(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&ArrayRef) -> Result<BooleanBuffer>,
    ) -> Result<DictFilterOutcome> {
        let mut n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        if mode == DictEvalMode::MaterializeOutput {
            n = n.min(self.family.max_rows());
        }
        if n == 0 || self.dictionary.eval_disabled {
            return Ok(DictFilterOutcome::Fallback);
        }

        // Verify the current (or next) page is dictionary-encoded before
        // touching or decompressing the dictionary page.
        loop {
            if let Some(fp) = &self.fast_page {
                if fp.rows_left() == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                if !is_dict_encoding(fp.header().encoding) {
                    return Ok(DictFilterOutcome::Fallback);
                }
                break;
            }
            if let Some(page) = self.page.as_mut() {
                if page.rows_left == 0 {
                    self.page = None;
                    continue;
                }
                if F::dictionary_indices_mut(&mut page.values).is_none() {
                    return Ok(DictFilterOutcome::Fallback);
                }
                break;
            }
            let Some(header) = self.next_data_page()? else {
                return Ok(DictFilterOutcome::Fallback);
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            let is_dict = is_dict_encoding(header.encoding);
            self.stashed = Some(header);
            if !is_dict {
                return Ok(DictFilterOutcome::Fallback);
            }
            break;
        }

        let Some(cache) =
            self.get_or_eval_dict_filter(key, null_matches, active_rows, dict_budget_bytes, eval)?
        else {
            return Ok(DictFilterOutcome::Fallback);
        };

        let mut out = BooleanBufferBuilder::new(n);
        let mut done = 0usize;
        let mut materialized = false;
        let mut reserved_for_batch = false;

        while done < n {
            if self.fast_page.is_some() {
                let left = self.fast_page.as_ref().map_or(0, FastPage::rows_left);
                if left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let enc = self.fast_page.as_ref().expect("checked").header().encoding;
                if !is_dict_encoding(enc) {
                    break;
                }
                match self.fast_page.as_mut().expect("checked") {
                    FastPage::Header {
                        header,
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                    } => {
                        let can_skip =
                            !materialized && can_whole_page_skip(self.nullable, header, &cache);
                        if can_skip {
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, false);
                            *rows_consumed += k;
                            *rows_left -= k;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                let record = *count_as_skipped;
                                self.fast_page = None;
                                if record {
                                    self.pages.record_page_skipped();
                                }
                            }
                            continue;
                        }
                        match mode {
                            DictEvalMode::SkipOnly => break,
                            DictEvalMode::FilterOnly => {
                                let Some(FastPage::Header {
                                    header,
                                    rows_consumed,
                                    ..
                                }) = self.fast_page.take()
                                else {
                                    unreachable!()
                                };
                                self.load_dict_keys_only(header, rows_consumed)?;
                                continue;
                            }
                            DictEvalMode::MaterializeOutput => {
                                if done > 0 && !materialized {
                                    break;
                                }
                                self.materialize_fast_page()?;
                                continue;
                            }
                        }
                    }
                    FastPage::V2Levels {
                        header,
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        let can_skip =
                            !materialized && can_whole_page_skip(self.nullable, header, &cache);
                        if can_skip {
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, false);
                            if k == *rows_left {
                                self.fast_page = None;
                            } else {
                                if self.nullable {
                                    levels.skip(k)?;
                                }
                                *rows_consumed += k;
                                *rows_left -= k;
                            }
                            done += k;
                            self.cursor_row += k as u64;
                            continue;
                        }
                        match mode {
                            DictEvalMode::SkipOnly => break,
                            DictEvalMode::FilterOnly => {
                                let Some(FastPage::V2Levels {
                                    header,
                                    rows_consumed,
                                    ..
                                }) = self.fast_page.take()
                                else {
                                    unreachable!()
                                };
                                self.load_dict_keys_only(header, rows_consumed)?;
                                continue;
                            }
                            DictEvalMode::MaterializeOutput => {
                                if done > 0 && !materialized {
                                    break;
                                }
                                self.materialize_fast_page()?;
                                continue;
                            }
                        }
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => match mode {
                        DictEvalMode::SkipOnly => break,
                        DictEvalMode::MaterializeOutput => {
                            if done > 0 && !materialized {
                                break;
                            }
                            self.materialize_fast_page()?;
                            continue;
                        }
                        DictEvalMode::FilterOnly => {
                            let k = (n - done).min(*rows_left);
                            let valid = eval_dict_keys(
                                self.nullable,
                                levels,
                                indices,
                                k,
                                &cache,
                                &mut self.scratch,
                                &mut self.scratch_keys,
                                &mut self.scratch_dense,
                                &mut out,
                            )?;
                            *rows_consumed += k;
                            *rows_left -= k;
                            *values_consumed += valid;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                self.fast_page = None;
                            }
                            continue;
                        }
                    },
                }
            }

            if self.page.is_some() {
                let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
                if page_rows == 0 {
                    self.page = None;
                    continue;
                }
                let is_dict_page = self
                    .page
                    .as_mut()
                    .and_then(|p| F::dictionary_indices_mut(&mut p.values))
                    .is_some();
                if !is_dict_page || mode == DictEvalMode::SkipOnly {
                    break;
                }
                self.flush_deferred_value_skips()?;
                match mode {
                    DictEvalMode::SkipOnly => unreachable!(),
                    DictEvalMode::FilterOnly => {
                        let k = (n - done).min(page_rows);
                        let page = self.page.as_mut().expect("checked");
                        let indices = F::dictionary_indices_mut(&mut page.values).expect("checked");
                        eval_dict_keys(
                            self.nullable,
                            &mut page.levels,
                            indices,
                            k,
                            &cache,
                            &mut self.scratch,
                            &mut self.scratch_keys,
                            &mut self.scratch_dense,
                            &mut out,
                        )?;
                        page.rows_left -= k;
                        done += k;
                        self.cursor_row += k as u64;
                        if page.rows_left == 0 {
                            self.page = None;
                        }
                    }
                    DictEvalMode::MaterializeOutput => {
                        if done > 0 && !materialized {
                            break;
                        }
                        if !reserved_for_batch {
                            let reserve = (n - done).min(MAX_RESERVE);
                            self.family.reserve(reserve)?;
                            self.batch.capacity = reserve;
                            reserved_for_batch = true;
                        }
                        let want = (n - done).min(page_rows);
                        let (mut eval_levels, mut eval_indices) = {
                            let page = self.page.as_mut().expect("checked");
                            let indices =
                                F::dictionary_indices_mut(&mut page.values).expect("checked");
                            (page.levels.clone(), indices.clone())
                        };
                        let got = self.read_page(want)?;
                        if got == 0 {
                            break;
                        }
                        eval_dict_keys(
                            self.nullable,
                            &mut eval_levels,
                            &mut eval_indices,
                            got,
                            &cache,
                            &mut self.scratch,
                            &mut self.scratch_keys,
                            &mut self.scratch_dense,
                            &mut out,
                        )?;
                        materialized = true;
                        done += got;
                        self.cursor_row += got as u64;
                        if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                            self.page = None;
                        }
                        if got < want {
                            break;
                        }
                    }
                }
                continue;
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            if !is_dict_encoding(header.encoding) {
                self.stashed = Some(header);
                break;
            }
            if can_whole_page_skip(self.nullable, &header, &cache) {
                if materialized {
                    self.stashed = Some(header);
                    break;
                }
                if header.rows <= n - done {
                    out.append_n(header.rows, false);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.fast_page = Some(FastPage::Header {
                        rows_left: header.rows,
                        header,
                        rows_consumed: 0,
                        count_as_skipped: true,
                    });
                }
                continue;
            }
            match mode {
                DictEvalMode::SkipOnly => {
                    self.stashed = Some(header);
                    break;
                }
                DictEvalMode::FilterOnly => {
                    self.load_dict_keys_only(header, 0)?;
                }
                DictEvalMode::MaterializeOutput => {
                    if done > 0 && !materialized {
                        self.stashed = Some(header);
                        break;
                    }
                    self.load(&header)?;
                }
            }
        }

        if done == 0 {
            return Ok(DictFilterOutcome::Fallback);
        }
        self.rows_left -= done as u64;
        let mask = out.finish();
        debug_assert_eq!(mask.len(), done);
        if materialized {
            let (len, nulls) = self.batch.take();
            debug_assert_eq!(len, done);
            let array = self.family.finish(len, nulls)?;
            Ok(DictFilterOutcome::EvaluatedWithArray { array, mask })
        } else {
            Ok(DictFilterOutcome::Evaluated(mask))
        }
    }
}

impl<F: Family> ChunkDecode for Chunk<F> {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        self.read_rows(n)
    }

    fn read_selected(&mut self, sel: &WindowSelection) -> Result<(ArrayRef, usize)> {
        self.read_selected_rows(sel)
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<BooleanBuffer> {
        self.eval_nulls_rows(n, keep_nulls)
    }

    fn eval_dict_filter(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&ArrayRef) -> Result<BooleanBuffer>,
    ) -> Result<DictFilterOutcome> {
        self.eval_dict_filter_rows(
            n,
            mode,
            key,
            null_matches,
            active_rows,
            dict_budget_bytes,
            eval,
        )
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    fn page_address(&self) -> Option<usize> {
        if let Some(p) = &self.page {
            return Some(p.buffer.as_ptr() as usize);
        }
        match &self.fast_page {
            Some(FastPage::V2Levels { buffer, .. } | FastPage::DictKeys { buffer, .. }) => {
                Some(buffer.as_ptr() as usize)
            }
            _ => None,
        }
    }
}

/// The reader of a column read as `Null`: it counts rows, and decompresses
/// and decodes nothing.
pub(super) struct NullChunk {
    pages: Pages,
    page_rows: usize,
    rows_left: u64,
    cursor_row: u64,
    stashed: Option<DataHeader>,
}

impl NullChunk {
    pub(super) fn new(pages: Pages, rows: u64) -> Self {
        Self {
            pages,
            page_rows: 0,
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
        }
    }

    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        while let Some(page) = self.pages.next()? {
            if let Page::Data(header) = page {
                return Ok(Some(header));
            }
        }
        Ok(None)
    }

    /// Advances by at most `n` rows. When `skipping` is true, data pages
    /// skipped whole without reading any of their rows are recorded in
    /// `pages_skipped`; normal reads and partial skips are not.
    fn advance(&mut self, n: usize, skipping: bool) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if self.page_rows == 0 {
                match self.next_data_page()? {
                    Some(header) => {
                        if let Some(loc) = header.location
                            && loc.first_row_index > self.cursor_row
                        {
                            if !skipping {
                                return Err(ParquetError::General(format!(
                                    "sparse page {} starts at row {}, expected row {}",
                                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                                )));
                            }
                            let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                                .unwrap_or(usize::MAX);
                            let rem = n - done;
                            if gap >= rem {
                                self.stashed = Some(header);
                                done += rem;
                                self.cursor_row += rem as u64;
                                break;
                            }
                            done += gap;
                            self.cursor_row = loc.first_row_index;
                        }
                        if skipping && header.rows <= n - done {
                            done += header.rows;
                            self.cursor_row += header.rows as u64;
                            self.pages.record_page_skipped();
                        } else {
                            self.page_rows = header.rows;
                        }
                    }
                    None => {
                        if skipping && self.pages.is_sparse() {
                            let rem = n - done;
                            done += rem;
                            self.cursor_row += rem as u64;
                        }
                        break;
                    }
                }
                continue;
            }
            let k = (n - done).min(self.page_rows);
            self.page_rows -= k;
            done += k;
            self.cursor_row += k as u64;
        }
        self.rows_left -= done as u64;
        Ok(done)
    }
}

impl ChunkDecode for NullChunk {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let rows = self.advance(n, false)?;
        Ok(Arc::new(NullArray::new(rows)))
    }

    fn read_selected(&mut self, sel: &WindowSelection) -> Result<(ArrayRef, usize)> {
        let consumed = self.advance(sel.len(), sel.is_empty())?;
        let selected = if consumed == sel.len() {
            sel.selected_count()
        } else {
            sel.slice(0, consumed).selected_count()
        };
        Ok((Arc::new(NullArray::new(selected)), consumed))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.advance(n, true)
    }

    fn eval_nulls(&mut self, n: usize, keep_nulls: bool) -> Result<BooleanBuffer> {
        let rows = self.advance(n, true)?;
        let mut out = BooleanBufferBuilder::new(rows);
        out.append_n(rows, keep_nulls);
        Ok(out.finish())
    }

    fn eval_dict_filter(
        &mut self,
        _n: usize,
        _mode: DictEvalMode,
        _key: &DictFilterKey,
        _null_matches: bool,
        _active_rows: usize,
        _dict_budget_bytes: usize,
        _eval: &mut dyn FnMut(&ArrayRef) -> Result<BooleanBuffer>,
    ) -> Result<DictFilterOutcome> {
        Ok(DictFilterOutcome::Fallback)
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    fn page_address(&self) -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dict_filter_cache_handles_zero_single_multi_and_wide_masks() {
        // Empty dictionary
        let empty = DictFilterCache::from_mask(&BooleanBuffer::new_unset(0), false);
        assert_eq!(empty.dict_len, 0);
        assert_eq!(empty.match_count, 0);
        assert_eq!(empty.single_hit, None);
        assert!(!empty.null_matches);

        // Zero matches across >64 entries with tail bits
        let mut b = BooleanBufferBuilder::new(131);
        b.append_n(131, false);
        let zero = DictFilterCache::from_mask(&b.finish(), true);
        assert_eq!(zero.dict_len, 131);
        assert_eq!(zero.match_count, 0);
        assert_eq!(zero.single_hit, None);
        assert!(zero.null_matches);
        for i in 0..131 {
            assert!(!zero.matches_key(i));
        }

        // Single hit in tail word (index 130)
        let mut b = BooleanBufferBuilder::new(131);
        for i in 0..131 {
            b.append(i == 130);
        }
        let single = DictFilterCache::from_mask(&b.finish(), false);
        assert_eq!(single.match_count, 1);
        assert_eq!(single.single_hit, Some(130));
        assert!(single.matches_key(130));
        assert!(!single.matches_key(0));
        assert!(!single.matches_key(129));

        // Multiple hits across full and tail words
        let mut b = BooleanBufferBuilder::new(131);
        for i in 0..131 {
            b.append(i == 3 || i == 64 || i == 130);
        }
        let multi = DictFilterCache::from_mask(&b.finish(), false);
        assert_eq!(multi.match_count, 3);
        assert_eq!(multi.single_hit, None);
        for i in 0..131u32 {
            assert_eq!(multi.matches_key(i), matches!(i, 3 | 64 | 130));
        }
    }

    #[test]
    fn rows_for_counts_slots_before_a_valid_value() {
        // Slots: 0 valid, 1 null, 2 null, 3 valid, 4 valid, 5 null
        let bits = [0b0001_1001u8];
        assert_eq!(rows_for(&bits, 6, 0), 0);
        assert_eq!(rows_for(&bits, 6, 1), 3);
        assert_eq!(rows_for(&bits, 6, 2), 4);
        assert_eq!(rows_for(&bits, 6, 3), 6);
        assert_eq!(rows_for(&bits, 6, 9), 6);

        let mut wide = vec![0u8; 40];
        wide[20] = 0b100;
        wide[33] = 1;
        assert_eq!(rows_for(&wide, 320, 0), 162);
        assert_eq!(rows_for(&wide, 320, 1), 264);
        assert_eq!(rows_for(&wide, 320, 2), 320);
    }

    #[test]
    fn null_chunk_counts_only_whole_page_skips() {
        use bytes::Bytes;
        use par1_format::page_header::{DataPageV1Header, write_data_page_v1_header};

        let mut chunk_bytes = Vec::new();
        for _ in 0..3 {
            write_data_page_v1_header(
                &mut chunk_bytes,
                &DataPageV1Header {
                    uncompressed_size: 4,
                    compressed_size: 4,
                    crc: None,
                    num_values: 10,
                    encoding: Encoding::PLAIN,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics: None,
                },
            )
            .unwrap();
            chunk_bytes.extend_from_slice(&[0u8; 4]);
        }
        let make = || {
            let pages = Pages::new(
                Bytes::from(chunk_bytes.clone()),
                4,
                30,
                None,
                1 << 20,
                false,
            );
            NullChunk::new(pages, 30)
        };

        // Full read: never increments `pages_skipped`.
        let mut full = make();
        assert_eq!(full.read(30).unwrap().len(), 30);
        assert_eq!(full.take_page_metrics(), PageMetrics::default());

        // Partial skip of first page (< 10 rows) then read: still 0 skipped pages.
        let mut partial = make();
        assert_eq!(partial.skip(5).unwrap(), 5);
        assert_eq!(partial.read(25).unwrap().len(), 25);
        assert_eq!(partial.take_page_metrics(), PageMetrics::default());

        // Skip 23 rows: skips pages 0 and 1 whole (2 skipped), partially skips page 2.
        let mut whole = make();
        assert_eq!(whole.skip(23).unwrap(), 23);
        let m = whole.take_page_metrics();
        assert_eq!((m.pages_decompressed, m.pages_skipped), (0, 2));
        assert_eq!(whole.read(7).unwrap().len(), 7);
        assert_eq!(whole.take_page_metrics(), PageMetrics::default());
    }

    #[test]
    fn dict_eval_state_bounds_cached_filters_and_releases_dictionary_body() {
        use std::cell::Cell;

        use arrow_array::Int32Array;
        use arrow_array::types::Int32Type;
        use arrow_schema::DataType;
        use bytes::Bytes;
        use par1_compress::{Compressor, Decompressor};
        use par1_format::page_header::{
            DataPageV1Header, DictionaryPageHeader, write_data_page_v1_header,
            write_dictionary_page_header,
        };
        use par1_format::types::{Compression, CompressionCodec};

        use super::super::fixed::{Fixed, Native};

        // Build one dictionary page [10, 20, 30] and two RLE_DICTIONARY data pages
        // (4 rows each, bit_width=2, RLE runs of index 1 and index 2).
        let mut chunk_bytes = Vec::new();
        let mut dict_body = Vec::new();
        for v in [10i32, 20, 30] {
            dict_body.extend_from_slice(&v.to_le_bytes());
        }
        let mut compressor = Compressor::try_new(Compression::SNAPPY).unwrap().unwrap();
        let mut compressed_dict = Vec::new();
        compressor
            .compress(&dict_body, &mut compressed_dict)
            .unwrap();
        write_dictionary_page_header(
            &mut chunk_bytes,
            &DictionaryPageHeader {
                uncompressed_size: dict_body.len(),
                compressed_size: compressed_dict.len(),
                crc: None,
                num_values: 3,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        chunk_bytes.extend_from_slice(&compressed_dict);

        for idx in [1u8, 2u8] {
            // bit_width = 2, RLE header = (4 << 1) = 8, value = idx
            let data_body = [2u8, 8u8, idx];
            let mut compressed_data = Vec::new();
            compressor
                .compress(&data_body, &mut compressed_data)
                .unwrap();
            write_data_page_v1_header(
                &mut chunk_bytes,
                &DataPageV1Header {
                    uncompressed_size: data_body.len(),
                    compressed_size: compressed_data.len(),
                    crc: None,
                    num_values: 4,
                    encoding: Encoding::RLE_DICTIONARY,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics: None,
                },
            )
            .unwrap();
            chunk_bytes.extend_from_slice(&compressed_data);
        }

        let make_chunk = || {
            let decompressor = Decompressor::try_new(CompressionCodec::SNAPPY).unwrap();
            let pages = Pages::new(
                Bytes::from(chunk_bytes.clone()),
                4,
                8,
                decompressor,
                1 << 20,
                false,
            );
            let family =
                Fixed::<Native<i32>, Int32Type>::try_new(Native::new(), &DataType::Int32).unwrap();
            Chunk::new(pages, 8, false, family)
        };

        // 1. Unfiltered read must NOT populate `dictionary.eval` (no pinned body).
        let mut unfiltered = make_chunk();
        let arr = unfiltered.read_rows(8).unwrap();
        assert_eq!(arr.len(), 8);
        assert!(unfiltered.dictionary.decoded.is_some());
        assert!(unfiltered.dictionary.eval.is_none());

        let key0 = DictFilterKey {
            filter_id: 0,
            target_type: DataType::Int32,
        };
        let key1 = DictFilterKey {
            filter_id: 1,
            target_type: DataType::Int32,
        };
        let entry_bytes = DictFilterCache::entry_bytes(3);
        let mut never_eval = |_: &ArrayRef| -> Result<BooleanBuffer> {
            panic!("cache hit or budget rejection must not invoke the evaluator");
        };

        // Enough budget to open the body and build the array, but not enough
        // to keep both together with the first entry. Ordinary decoding must
        // still find the header, and the rejected body must not stay pinned.
        let mut rejected = make_chunk();
        assert!(matches!(
            rejected
                .eval_dict_filter_rows(
                    2,
                    DictEvalMode::FilterOnly,
                    &key0,
                    false,
                    2,
                    dict_body.len() + entry_bytes,
                    &mut never_eval
                )
                .unwrap(),
            DictFilterOutcome::Fallback
        ));
        assert!(rejected.dictionary.pending.is_some());
        assert!(rejected.dictionary.eval.is_none());
        assert_eq!(rejected.pages.kept_capacity(), 0);
        assert_eq!(rejected.read_rows(8).unwrap().to_data(), arr.to_data());

        // Allow the array, body, and one entry, with less than a second
        // entry's worth of spare space even after handing off the body.
        let mut filtered = make_chunk();
        let eval_calls = Cell::new(0);
        let budget = arr.get_array_memory_size() + dict_body.len() + entry_bytes;
        let eval = |dict: &ArrayRef, value| {
            eval_calls.set(eval_calls.get() + 1);
            let ints = dict.as_any().downcast_ref::<Int32Array>().unwrap();
            let mut b = BooleanBufferBuilder::new(ints.len());
            for i in 0..ints.len() {
                b.append(ints.value(i) == value);
            }
            Ok(b.finish())
        };
        let out0 = filtered
            .eval_dict_filter_rows(
                2,
                DictEvalMode::FilterOnly,
                &key0,
                false,
                2,
                budget,
                &mut |dict| eval(dict, 20),
            )
            .unwrap();
        assert!(matches!(out0, DictFilterOutcome::Evaluated(ref m) if m.count_set_bits() == 2));
        assert_eq!(eval_calls.get(), 1);
        let state = filtered.dictionary.eval.as_ref().unwrap();
        assert!(state.body.is_some());
        assert!(state.body_bytes >= dict_body.len());
        assert_eq!(state.cache.len(), 1);

        // A distinct key does not fit. Rejection consumes no rows and keeps
        // the original entry available for the second half of the same page.
        assert!(matches!(
            filtered
                .eval_dict_filter_rows(
                    2,
                    DictEvalMode::FilterOnly,
                    &key1,
                    false,
                    2,
                    budget,
                    &mut never_eval
                )
                .unwrap(),
            DictFilterOutcome::Fallback
        ));
        assert_eq!(filtered.dictionary.eval.as_ref().unwrap().cache.len(), 1);
        let out1 = filtered
            .eval_dict_filter_rows(
                2,
                DictEvalMode::FilterOnly,
                &key0,
                false,
                2,
                budget,
                &mut never_eval,
            )
            .unwrap();
        assert!(matches!(out1, DictFilterOutcome::Evaluated(ref m) if m.count_set_bits() == 2));

        // Repeat the miss on the next page and compare ordinary fallback
        // rows with the same rows from the unfiltered decode.
        assert!(matches!(
            filtered
                .eval_dict_filter_rows(
                    2,
                    DictEvalMode::FilterOnly,
                    &key1,
                    false,
                    2,
                    budget,
                    &mut never_eval
                )
                .unwrap(),
            DictFilterOutcome::Fallback
        ));
        assert_eq!(
            filtered.read_rows(2).unwrap().to_data(),
            arr.slice(4, 2).to_data()
        );
        assert!(filtered.dictionary.decoded.is_some());
        let state = filtered.dictionary.eval.as_ref().unwrap();
        assert!(state.body.is_none(), "ordinary decode must take the body");
        assert_eq!(state.body_bytes, 0);

        // With room for a second filter, materialize output while evaluating
        // the new static mask on the rest of the page.
        let out2 = filtered
            .eval_dict_filter_rows(
                2,
                DictEvalMode::MaterializeOutput,
                &key1,
                false,
                2,
                1 << 20,
                &mut |dict| eval(dict, 30),
            )
            .unwrap();
        assert!(matches!(
            out2,
            DictFilterOutcome::EvaluatedWithArray { ref array, ref mask }
            if array.len() == 2 && mask.count_set_bits() == 2
        ));
        assert_eq!(eval_calls.get(), 2);
    }
}
