//! Shared value-decoding contract ([`ValueDecoder`]) and page value-stream
//! types shared by [`super::flat_leaf`] and [`super::nested_leaf`].

use std::any::Any;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::Mask;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::ColumnData;
use par1_ir::{IrColumn, IrNulls};
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::byte_stream_split::ByteStreamSplitDecoder;
use par1_kernel::delta::{
    DeltaBitPackDecoder, DeltaByteArrayDecoder, DeltaLengthDecoder, DeltaValue,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::HybridDecoder;

use super::flat_leaf::{DictEvalState, DictSelectCtx};
use super::page::{DataHeader, DecompressingPage, DictionaryHeader, Page, PageBuffer, Pages};
use crate::selection::MaskSlice;

/// Partially or fully decompressed dictionary page retained across batches
/// after a sparse dictionary resolution so subsequent batches (or a transition
/// to full dictionary decoding) finish or reuse it without decompressing the
/// dictionary page a second time.
pub(super) enum SparseDictCursor {
    Stream(Box<DecompressingPage>),
    Full(PageBuffer),
}

/// Minimum dictionary entry count to consider deferred sparse dictionary
/// resolution on selective reads (tiny dictionaries are cheap to decode whole).
pub(super) const SPARSE_DICT_MIN_ENTRIES: usize = 256;

/// Accumulator for surviving dictionary indices and slot validity collected
/// across sparse selective runs/pages before resolving the dictionary once per
/// batch.
pub(super) struct PendingSparseDict {
    pub(super) keys: Vec<u32>,
    pub(super) validity: BitBufferBuilder,
    pub(super) slots: usize,
    pub(super) all_valid: bool,
}

impl Default for PendingSparseDict {
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            validity: BitBufferBuilder::new(0),
            slots: 0,
            all_valid: true,
        }
    }
}

impl PendingSparseDict {
    pub(super) fn clear(&mut self) {
        self.keys.clear();
        self.validity.truncate(0);
        self.slots = 0;
        self.all_valid = true;
    }

    #[inline]
    pub(super) fn push_valid(&mut self, count: usize) {
        if !self.all_valid && count > 0 {
            self.validity.append_n(count, true);
        }
        self.slots += count;
    }

    #[inline]
    pub(super) fn push_nulls(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        if self.all_valid {
            self.validity.append_n(self.slots, true);
            self.all_valid = false;
        }
        self.validity.append_n(count, false);
        self.slots += count;
    }

    #[inline]
    pub(super) fn push_bits(&mut self, bits: &[u8], count: usize) {
        if count == 0 {
            return;
        }
        if self.all_valid {
            self.validity.append_n(self.slots, true);
            self.all_valid = false;
        }
        self.validity.append_bitmap(bits, 0, count);
        self.slots += count;
    }

    pub(super) fn flush(
        &mut self,
        family: &mut dyn DynValueDecoder,
        pages: &mut Pages,
        dictionary: &mut Dictionary,
        batch: &mut Batch,
        prefer_cached: bool,
        retain_cursor: bool,
    ) -> Result<()> {
        if self.slots == 0 {
            return Ok(());
        }
        let slots = self.slots;
        if self.keys.is_empty() {
            family.nulls(slots)?;
            batch.null(slots);
        } else {
            let dict_len = dictionary
                .pending
                .as_ref()
                .map_or(0, |h| h.num_values as usize);
            let use_cached = dictionary.decoded.is_some()
                || dictionary.sparse_resolved
                || prefer_cached
                || self.keys.len().saturating_mul(8) > dict_len;
            let slots_val = (!self.all_valid).then_some(self.validity.as_slice());
            if use_cached {
                family
                    .gather_sparse_dict_cached(pages, dictionary, &self.keys, slots, slots_val)?;
            } else {
                let dict_hdr = dictionary.pending.as_ref().ok_or_else(|| {
                    ParquetError::General(
                        "sparse dictionary flush without pending dictionary header".to_string(),
                    )
                })?;
                let mut cursor_slot = None;
                let cursor_out = retain_cursor.then_some(&mut cursor_slot);
                family.resolve_sparse_dict(
                    pages, dict_hdr, &self.keys, slots, slots_val, cursor_out,
                )?;
                if let Some(cursor) = cursor_slot {
                    dictionary.sparse_cursor = Some(cursor);
                }
                dictionary.sparse_resolved = true;
            }
            if self.all_valid {
                batch.valid(slots);
            } else {
                batch.bits(self.validity.as_slice(), slots, self.keys.len());
            }
        }
        self.clear();
        Ok(())
    }
}

/// The values section of a data page, with the position of the next value:
/// PLAIN, in the dictionary (or boolean `RLE`) encoding of its
/// [`ValueDecoder`], which `E` decodes, or in a DELTA encoding or
/// BYTE_STREAM_SPLIT, which `X` decodes.
///
/// Each method of a value decoder matches on it once per call, never per
/// value.
pub(super) enum Values<'a, E, X> {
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

/// The dictionary page of a chunk: its header until a dictionary-encoded
/// data page is loaded, then its entries, shared by the pages that use it.
pub(super) struct Dictionary {
    pub(super) pending: Option<DictionaryHeader>,
    pub(super) decoded: Option<Arc<dyn Any + Send + Sync>>,
    pub(super) eval: Option<DictEvalState>,
    /// Set once dictionary pre-evaluation is permanently disabled for this
    /// chunk (for example budget exceeded, overflow, or lossy entries).
    pub(super) eval_disabled: bool,
    /// Set once a non-empty sparse dictionary resolution has decompressed the
    /// dictionary page for this chunk, so a second batch materializes and
    /// caches `decoded` instead of re-decompressing the dictionary.
    pub(super) sparse_resolved: bool,
    /// Resumable partially or fully decompressed dictionary page retained after
    /// an earlier sparse resolution when more rows remain in the chunk.
    pub(super) sparse_cursor: Option<SparseDictCursor>,
}

impl Dictionary {
    /// The dictionary of a chunk before its first page.
    pub(super) fn new() -> Self {
        Self {
            pending: None,
            decoded: None,
            eval: None,
            eval_disabled: false,
            sparse_resolved: false,
            sparse_cursor: None,
        }
    }

    /// Keeps the dictionary page `header` for later.
    pub(super) fn keep(&mut self, header: DictionaryHeader) {
        self.pending = Some(header);
    }
}

/// The decoder of the values section `section` of a data page in
/// `encoding`, for `decoder`: PLAIN, the decoder's other encoding, with the
/// chunk's dictionary decoded from `pages` if it needs it, or a DELTA
/// encoding or BYTE_STREAM_SPLIT.
pub(super) fn values_of<'a, F: ValueDecoder>(
    decoder: &F,
    encoding: EncodingCode,
    section: &'a [u8],
    dictionary: &mut Dictionary,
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
        | Encoding::BYTE_STREAM_SPLIT) => match decoder.other(e, section) {
            Some(decoder) => Ok(Values::Other(decoder?)),
            None => Err(not_decoded(e)),
        },
        e => {
            let dictionary = DictionaryCtx { dictionary, pages };
            match decoder.encoded(e, section, dictionary) {
                Some(decoder) => Ok(Values::Encoded(decoder?)),
                None => Err(not_decoded(e)),
            }
        }
    }
}

/// The header of the next data page of `pages`, keeping a dictionary page
/// before it in `dictionary` for later.
#[inline]
pub(super) fn next_data_page(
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

/// The dictionary of a chunk, for a value decoder that builds the decoder
/// of a dictionary-encoded page: see [`Self::get`].
pub(super) struct DictionaryCtx<'c> {
    pub(super) dictionary: &'c mut Dictionary,
    pub(super) pages: &'c mut Pages,
}

impl<'c> DictionaryCtx<'c> {
    /// Creates a dictionary context borrowing `dictionary` and `pages`.
    pub(super) fn new(dictionary: &'c mut Dictionary, pages: &'c mut Pages) -> Self {
        Self { dictionary, pages }
    }
    /// The entries of the dictionary, decoded by `decode` from the PLAIN
    /// body of the dictionary page and its number of entries the first
    /// time; an error if the chunk has no dictionary page.
    pub(super) fn get<D: Send + Sync + 'static>(
        self,
        decode: impl FnOnce(&PageBuffer, usize) -> Result<D>,
    ) -> Result<Arc<D>> {
        if let Some(dict) = &self.dictionary.decoded {
            return Ok(Arc::clone(dict)
                .downcast::<D>()
                .expect("dictionary type matches decoder"));
        }
        if let Some(eval) = self.dictionary.eval.as_mut()
            && let Some((body, len)) = eval.take_body()
        {
            let dict = Arc::new(decode(&body, len)?);
            self.dictionary.decoded = Some(Arc::clone(&dict) as Arc<dyn Any + Send + Sync>);
            // A dictionary that copied its entries out no longer needs the
            // body, which filter evaluation allocated outside the pool
            self.pages.recycle(body);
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
        let body = if let Some(cursor) = self.dictionary.sparse_cursor.take() {
            match cursor {
                SparseDictCursor::Full(buf) => buf,
                SparseDictCursor::Stream(mut dp) => {
                    if !dp.is_done() {
                        self.pages.finish_decompressing(&mut dp)?;
                    }
                    dp.into_page_buffer()?
                }
            }
        } else {
            self.pages.body(&header.body)?
        };
        let len = header.num_values as usize;
        let dict = Arc::new(decode(&body, len)?);
        self.dictionary.decoded = Some(Arc::clone(&dict) as Arc<dyn Any + Send + Sync>);
        Ok(dict)
    }
}

/// The [`ValueDecoder::encoded`] of a decoder whose other encoding is the
/// dictionary: the indices of a page in `encoding` `PLAIN_DICTIONARY` or
/// `RLE_DICTIONARY` in `section`, with the dictionary, which `decode`
/// decodes from the dictionary page; `None` for another encoding.
pub(super) fn indices<'a, D: Send + Sync + 'static>(
    encoding: Encoding,
    section: &'a [u8],
    dictionary: DictionaryCtx<'_>,
    decode: impl FnOnce(&PageBuffer, usize) -> Result<D>,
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

/// How byte-view decoders own long (`> 12B`) string bytes for the current
/// data page slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ViewPackMode {
    /// Reference `page.buffer` directly; if `finish_selected_ir` runs later,
    /// `compact_sparse_buffers` decides whether to retain or compact it.
    #[default]
    Default,
    /// Page-lifetime zero-copy mode: reference `page.buffer` directly and mark
    /// its slot kept so `compact_sparse_buffers` skips it without scanning or
    /// copying.
    ZeroCopy,
    /// Single-pass direct-pack mode: never register `page.buffer`; copy
    /// surviving `> 12B` strings directly into a compact pooled arena while
    /// L1-hot and mark that arena kept.
    DirectPack,
}

/// The page that values come from.
pub(super) struct PageCtx<'a> {
    /// The body of the page, levels included.
    pub(super) buffer: &'a PageBuffer,
    /// Where the values section starts in `buffer`.
    pub(super) values_start: usize,
    /// A number unique to the page among the pages of the chunk.
    pub(super) id: u64,
    /// The rows of the page not read yet, those being decoded included: at
    /// least its values left.
    pub(super) rows_left: usize,
    /// Byte-view buffer ownership strategy for this page slice.
    pub(super) pack_mode: ViewPackMode,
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
    pub(super) fn validity(&self, rows: usize) -> Result<Mask<'_>> {
        if rows >= self.len {
            Ok(Mask::with_valid(self.bits, 0, self.len, self.valid)?)
        } else {
            Ok(Mask::new(self.bits, 0, rows)?)
        }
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

/// The validity of the batch being built, made only once a null comes.
#[derive(Default)]
pub(super) struct Batch {
    validity: Option<BitBufferBuilder>,
    nulls: usize,
    len: usize,
    pub(super) capacity: usize,
}

impl Batch {
    fn validity(&mut self) -> &mut BitBufferBuilder {
        let (len, capacity) = (self.len, self.capacity);
        self.validity.get_or_insert_with(|| {
            let mut b = BitBufferBuilder::new(capacity.max(len));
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
        Ok(b.try_reserve(n)?)
    }

    pub(super) fn take_ir(&mut self) -> (usize, Option<IrNulls>) {
        let len = std::mem::take(&mut self.len);
        let nulls = std::mem::take(&mut self.nulls);
        let validity = self.validity.take().map(|b| {
            let (bits, written) = b.finish();
            debug_assert_eq!(written, len);
            IrNulls::new(par1_ir::column::Values::Owned(bits), 0, len, Some(nulls))
                .expect("count and width match the constructed bitmap")
        });
        (len, validity)
    }
}

/// The most rows a read reserves room for before decoding them.
pub(super) const MAX_RESERVE: usize = 1 << 16;

/// Context passed into [`ValueDecoder::select_page`] and [`select_dict_indices`],
/// reusing caller scratch buffers without heap allocations.
pub(super) struct SelectCtx<'a, 'l> {
    pub(super) nullable: bool,
    pub(super) levels: &'a mut LevelDecoder<'l>,
    pub(super) page: &'a PageCtx<'a>,
    pub(super) sel: &'a MaskSlice<'a>,
    pub(super) scratch: &'a mut BitBufferBuilder,
    pub(super) scratch_keys: &'a mut Vec<u32>,
    pub(super) batch: &'a mut Batch,
}

/// Decoding of the values of a column of one physical type to one Arrow
/// type: the buffers of the batch being built, and how each encoding of a
/// page appends to them.
///
/// Every method appends to the batch's buffers and advances `values`; on an
/// error the reader is not used again, so neither needs restoring.
pub(super) trait ValueDecoder: Send + 'static {
    /// The decoded dictionary page, for a decoder whose other encoding is
    /// the dictionary.
    type Dict: Send + Sync + 'static;
    /// The decoder of the value decoder's encoding besides PLAIN.
    type Encoded<'a>: Send;
    /// The decoder of the DELTA encodings and BYTE_STREAM_SPLIT that the
    /// physical type allows ([`Never`] for none).
    type Other<'a>: Send;

    /// The decoder of the values section `section` of a page in `encoding`
    /// (not PLAIN), if that is the value decoder's other encoding;
    /// `dictionary` gives the chunk's dictionary to the dictionary encodings.
    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_>,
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
    /// reached its cap on value bytes, or (for a flat leaf read as an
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

    /// Takes the batch of `len` slots, leaving the buffers empty.
    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn>;

    /// The `n` PLAIN values of `body` and entries that must not be returned.
    /// Returns `None` when the values cannot fit one column. The decoder
    /// holds no slot before or after this call.
    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        let mut values = Values::Plain {
            data: body.as_slice(),
            pos: 0,
        };
        let page = PageCtx {
            buffer: body,
            values_start: 0,
            id: u64::MAX,
            rows_left: n,
            pack_mode: ViewPackMode::Default,
        };
        let taken = self.dense(&mut values, &page, n)?;
        if taken < n {
            // The bytes are not kept: they do not fit one array
            let _ = self.finish_ir(taken, None);
            return Ok(None);
        }
        Ok(Some((self.finish_ir(n, None)?, None)))
    }

    /// Mutable access to the dictionary index decoder when `values` is a
    /// dictionary-encoded page; `None` otherwise.
    fn dictionary_indices_mut<'a, 'b>(
        _values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        None
    }

    /// Whether [`Self::eval_select_dict_page`] supports fused single-pass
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
    fn eval_select_dict_page<'a>(
        &mut self,
        _values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _ctx: &mut DictSelectCtx<'_, '_>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional encoding-specialized scattered selective decode for
    /// `ctx.sel.len()` rows of the current data page
    /// (`ctx.sel.len() <= ctx.page.rows_left`).
    ///
    /// When [`SelectPage::Handled`] is returned, `ctx.levels`, `values`,
    /// `ctx.batch`, and `self` have advanced by `consumed_rows` window rows
    /// (with only selected rows emitted into `self` and `ctx.batch`). When
    /// [`SelectPage::Fallback`] is returned, zero state was modified.
    fn select_page<'a>(
        &mut self,
        _values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage> {
        Ok(SelectPage::Fallback)
    }

    /// Decodes only the non-null values selected by `value_mask` (length equal
    /// to the total encoded values in the current block) directly in one pass,
    /// optionally spreading surviving values into `slots` when some surviving
    /// slots are null (`slots.valid == value_mask.selected()`).
    ///
    /// Returns `Ok(true)` when handled, or `Ok(false)` with no state modified
    /// to let the caller fall back to per-run decoding.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-pass masked value decoder reusing caller scratch"
    )]
    fn select_masked_values<'a>(
        &mut self,
        _values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _page: &PageCtx<'_>,
        _value_mask: &MaskSlice<'_>,
        _slots: Option<&Slots<'_>>,
        _scratch: &mut BitBufferBuilder,
        _scratch_keys: &mut Vec<u32>,
        _batch: &mut Batch,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Finishes a selective batch (e.g. compacting sparse byte-view buffers).
    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        self.finish_ir(len, nulls)
    }

    /// Whether this decoder supports resolving sparse dictionary keys directly
    /// from a raw `PLAIN` dictionary page without materializing `Self::Dict`.
    fn supports_sparse_dict(&self) -> bool {
        false
    }

    /// Resolves `keys` (valid dictionary indices for `slots` output slots)
    /// directly from `dict_header` without populating `Dictionary::decoded`.
    /// When `slots_validity` is `Some(bits)`, `bits` holds `slots` validity
    /// bits with `keys.len()` set bits; when `None`, all `slots == keys.len()`
    /// slots are valid.
    fn resolve_sparse_dict(
        &mut self,
        _pages: &mut Pages,
        _dict_header: &DictionaryHeader,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<&[u8]>,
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
        _slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        unreachable!("gather_sparse_dict_cached called when supports_sparse_dict is false")
    }

    /// The decoder as the one of byte arrays read as views, for the paths
    /// of a flat leaf that build views themselves.
    fn as_views(&mut self) -> Option<&mut super::bytes::Views> {
        None
    }
}

/// Type-erased page values decoder stored inside [`PinnedPage`] so page
/// drivers ([`super::flat_leaf::FlatLeaf`], [`super::nested_leaf::NestedLeaf`],
/// [`super::dict::DictFamily`]) do not monomorphize per value decoder.
pub(super) type ErasedValues = Box<dyn Any + Send>;

/// Object-safe wrapper around [`ValueDecoder`]. Every method runs at page or
/// batch granularity (thousands of rows per call), so one vtable dispatch per
/// page avoids ~150 monomorphizations of the leaf drivers with negligible
/// runtime cost.
pub(super) trait DynValueDecoder: Send + 'static {
    fn open_values(
        &self,
        encoding: EncodingCode,
        section: &'static [u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues>;

    fn max_rows(&self) -> usize;
    fn reserve(&mut self, rows: usize) -> Result<()>;
    fn dense(&mut self, values: &mut dyn Any, page: &PageCtx<'_>, n: usize) -> Result<usize>;
    fn spaced(
        &mut self,
        values: &mut dyn Any,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize>;
    fn nulls(&mut self, n: usize) -> Result<()>;
    fn skip(&mut self, values: &mut dyn Any, n: usize) -> Result<()>;
    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn>;
    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>>;
    fn dictionary_indices_mut<'b>(
        &self,
        values: &'b mut dyn Any,
    ) -> Option<&'b mut HybridDecoder<'static>>;
    fn plain_mut<'b>(&self, values: &'b mut dyn Any) -> Option<(&'b [u8], &'b mut usize)>;
    fn supports_dict_select(&self) -> bool;
    fn eval_select_dict_page(
        &mut self,
        values: &mut dyn Any,
        ctx: &mut DictSelectCtx<'_, '_>,
    ) -> Result<bool>;
    fn select_page(
        &mut self,
        values: &mut dyn Any,
        ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage>;
    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-pass masked value decoder reusing caller scratch"
    )]
    fn select_masked_values(
        &mut self,
        values: &mut dyn Any,
        page: &PageCtx<'_>,
        value_mask: &MaskSlice<'_>,
        slots: Option<&Slots<'_>>,
        scratch: &mut BitBufferBuilder,
        scratch_keys: &mut Vec<u32>,
        batch: &mut Batch,
    ) -> Result<bool>;
    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn>;
    fn supports_sparse_dict(&self) -> bool;
    fn resolve_sparse_dict(
        &mut self,
        pages: &mut Pages,
        dict_header: &DictionaryHeader,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
        cursor_out: Option<&mut Option<SparseDictCursor>>,
    ) -> Result<()>;
    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut Pages,
        dictionary: &mut Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()>;
    fn as_views(&mut self) -> Option<&mut super::bytes::Views>;
}

impl<F: ValueDecoder> DynValueDecoder for F {
    fn open_values(
        &self,
        encoding: EncodingCode,
        section: &'static [u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues> {
        let v = values_of(self, encoding, section, dictionary, pages)?;
        Ok(Box::new(v))
    }

    fn max_rows(&self) -> usize {
        ValueDecoder::max_rows(self)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        ValueDecoder::reserve(self, rows)
    }

    fn dense(&mut self, values: &mut dyn Any, page: &PageCtx<'_>, n: usize) -> Result<usize> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::dense(self, values, page, n)
    }

    fn spaced(
        &mut self,
        values: &mut dyn Any,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::spaced(self, values, page, slots)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        ValueDecoder::nulls(self, n)
    }

    fn skip(&mut self, values: &mut dyn Any, n: usize) -> Result<()> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::skip(self, values, n)
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        ValueDecoder::finish_ir(self, len, nulls)
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        ValueDecoder::dictionary_column(self, body, n)
    }

    fn dictionary_indices_mut<'b>(
        &self,
        values: &'b mut dyn Any,
    ) -> Option<&'b mut HybridDecoder<'static>> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        F::dictionary_indices_mut(values)
    }

    fn plain_mut<'b>(&self, values: &'b mut dyn Any) -> Option<(&'b [u8], &'b mut usize)> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        match values {
            Values::Plain { data, pos } => Some((data, pos)),
            _ => None,
        }
    }

    fn supports_dict_select(&self) -> bool {
        ValueDecoder::supports_dict_select(self)
    }

    fn eval_select_dict_page(
        &mut self,
        values: &mut dyn Any,
        ctx: &mut DictSelectCtx<'_, '_>,
    ) -> Result<bool> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::eval_select_dict_page(self, values, ctx)
    }

    fn select_page(
        &mut self,
        values: &mut dyn Any,
        ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::select_page(self, values, ctx)
    }

    fn select_masked_values(
        &mut self,
        values: &mut dyn Any,
        page: &PageCtx<'_>,
        value_mask: &MaskSlice<'_>,
        slots: Option<&Slots<'_>>,
        scratch: &mut BitBufferBuilder,
        scratch_keys: &mut Vec<u32>,
        batch: &mut Batch,
    ) -> Result<bool> {
        let values = values
            .downcast_mut::<Values<'static, F::Encoded<'static>, F::Other<'static>>>()
            .expect("page values type matches decoder");
        ValueDecoder::select_masked_values(
            self,
            values,
            page,
            value_mask,
            slots,
            scratch,
            scratch_keys,
            batch,
        )
    }

    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        ValueDecoder::finish_selected_ir(self, len, nulls)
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
        slots_validity: Option<&[u8]>,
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
        slots_validity: Option<&[u8]>,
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

    fn as_views(&mut self) -> Option<&mut super::bytes::Views> {
        ValueDecoder::as_views(self)
    }
}

/// Outcome of [`ValueDecoder::select_page`].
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

/// Compresses the selected bits of `sel_word` (`sel_word & valid_word`) down
/// to dense validity-index coordinates (`0..valid_word.count_ones()`).
#[inline(always)]
fn compress_selected_to_dense_portable(sel_word: u64, valid_word: u64) -> u64 {
    let mut sv = sel_word & valid_word;
    let mut dense_mask = 0u64;
    while sv != 0 {
        let tz = sv.trailing_zeros();
        let dense_idx = (valid_word & ((1u64 << tz) - 1)).count_ones();
        dense_mask |= 1u64 << dense_idx;
        sv &= sv - 1;
    }
    dense_mask
}

/// [`select_dict_runs_nullable_with`] with one hardware `pext` per mixed-null
/// word.
///
/// # Safety
///
/// BMI2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn select_dict_runs_nullable_bmi2<T: Copy + Default>(
    ctx: &mut SelectCtx<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    out: &mut Vec<T>,
    select_dense: impl FnMut(
        &mut HybridDecoder<'_>,
        &[u64],
        usize,
        usize,
        Option<usize>,
        &mut Vec<T>,
    ) -> Result<usize>,
) -> Result<usize> {
    select_dict_runs_nullable_with(ctx, indices, out, select_dense, |sel, valid| {
        std::arch::x86_64::_pext_u64(sel, valid)
    })
}

/// Nullable loop of [`select_dict_runs`], parameterized over `compress` so
/// BMI2 `pext` inlines directly into its `#[target_feature(enable = "bmi2")]`
/// caller without per-word feature checks.
#[inline(always)]
fn select_dict_runs_nullable_with<T: Copy + Default>(
    ctx: &mut SelectCtx<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    out: &mut Vec<T>,
    mut select_dense: impl FnMut(
        &mut HybridDecoder<'_>,
        &[u64],
        usize,
        usize,
        Option<usize>,
        &mut Vec<T>,
    ) -> Result<usize>,
    mut compress: impl FnMut(u64, u64) -> u64,
) -> Result<usize> {
    let total = ctx.sel.len();
    let Some(bounds) = ctx.sel.selected_bounds() else {
        if total > 0 {
            let valid = ctx.levels.count_max(total)?;
            if valid > 0 {
                indices.skip(valid)?;
            }
        }
        return Ok(total);
    };
    if bounds.start > 0 {
        let valid = ctx.levels.count_max(bounds.start)?;
        if valid > 0 {
            indices.skip(valid)?;
        }
    }
    let active_end = bounds.end;
    let mut pos = bounds.start;
    while pos < active_end {
        let mut zero_rows = 0usize;
        while pos + zero_rows < active_end {
            let (w, width) = ctx.sel.word_at(pos + zero_rows);
            let take = width.min(active_end - (pos + zero_rows));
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
        if zero_rows > 0 {
            let valid = ctx.levels.count_max(zero_rows)?;
            if valid > 0 {
                indices.skip(valid)?;
            }
            pos += zero_rows;
            if pos >= active_end {
                break;
            }
        }

        let rem = active_end - pos;
        let all_valid = ctx.levels.skip_max_runs(rem)?;
        if all_valid > 0 {
            let known = (pos == bounds.start && all_valid == rem).then_some(ctx.sel.selected());
            let emitted = select_dense(
                indices,
                ctx.sel.words(),
                ctx.sel.bit_offset() + pos,
                all_valid,
                known,
                out,
            )?;
            if emitted > 0 {
                ctx.batch.valid(emitted);
            }
            pos += all_valid;
            continue;
        }

        let (raw_w, raw_width) = ctx.sel.word_at(pos);
        let width = raw_width.min(rem);
        let full_mask = low_bits(width as u32);
        let w = raw_w & full_mask;
        ctx.scratch.truncate(0);
        let nulls = ctx.levels.decode_validity(width, ctx.scratch)?;
        let v_word = if nulls == 0 {
            full_mask
        } else if nulls == width {
            0
        } else {
            read_u64_le(ctx.scratch.as_slice(), 0) & full_mask
        };
        let valid = v_word.count_ones() as usize;
        let sel_valid = w & v_word;
        let sel_total = w.count_ones() as usize;
        if sel_valid == 0 {
            if valid > 0 {
                indices.skip(valid)?;
            }
            out.resize(out.len() + sel_total, T::default());
            ctx.batch.null(sel_total);
            pos += width;
            continue;
        }
        if v_word == full_mask {
            let emitted = select_dense(indices, &[w], 0, width, Some(sel_total), out)?;
            debug_assert_eq!(emitted, sel_total);
            ctx.batch.valid(emitted);
            pos += width;
            continue;
        }

        let dense_mask = compress(w, v_word);
        let start = out.len();
        let k_valid = select_dense(
            indices,
            &[dense_mask],
            0,
            valid,
            Some(sel_valid.count_ones() as usize),
            out,
        )?;
        debug_assert_eq!(k_valid, sel_valid.count_ones() as usize);
        if k_valid == sel_total {
            ctx.batch.valid(sel_total);
        } else {
            if let Err(e) = reserve(out, sel_total - k_valid) {
                out.truncate(start);
                return Err(e);
            }
            out.resize(start + sel_total, T::default());
            let mut rem_w = w;
            let mut out_idx = sel_total;
            let mut vi = k_valid;
            let mut out_valid_word = 0u64;
            while rem_w != 0 {
                let bit = rem_w.ilog2();
                rem_w ^= 1u64 << bit;
                out_idx -= 1;
                if (v_word & (1u64 << bit)) != 0 {
                    vi -= 1;
                    out[start + out_idx] = out[start + vi];
                    out_valid_word |= 1u64 << out_idx;
                } else {
                    out[start + out_idx] = T::default();
                }
            }
            debug_assert_eq!(out_idx, 0);
            debug_assert_eq!(vi, 0);
            ctx.batch.append_word(out_valid_word, sel_total);
        }
        pos += width;
    }
    let tail = total - active_end;
    if tail > 0 {
        let valid = ctx.levels.count_max(tail)?;
        if valid > 0 {
            indices.skip(valid)?;
        }
    }
    Ok(total)
}

/// Run-native dictionary selection driver for decoders that gather fixed-width
/// or view values directly through a `par1_kernel` dense selector
/// (`select_dict_dense_counted` / `select_dict_views_dense_counted`) without
/// stopping mid-window.
///
/// - Uses cached `ctx.sel.selected_bounds()` to skip leading and trailing
///   unselected ranges via `HybridDecoder::skip` without scanning mask words.
/// - Non-nullable columns and all-valid definition-level RLE spans are passed
///   whole to `select_dense` with precomputed selection counts, avoiding
///   redundant `WordMask::count_range` passes.
/// - Mixed-null words compress selected valid rows into dense-index masks and
///   scatter gathered values backward in-place with `T::default()` at null
///   slots.
pub(super) fn select_dict_runs<T: Copy + Default>(
    ctx: &mut SelectCtx<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    out: &mut Vec<T>,
    mut select_dense: impl FnMut(
        &mut HybridDecoder<'_>,
        &[u64],
        usize,
        usize,
        Option<usize>,
        &mut Vec<T>,
    ) -> Result<usize>,
) -> Result<usize> {
    let total = ctx.sel.len();
    let total_selected = ctx.sel.selected();
    reserve(out, total_selected)?;

    if !ctx.nullable {
        let Some(bounds) = ctx.sel.selected_bounds() else {
            if total > 0 {
                indices.skip(total)?;
            }
            return Ok(total);
        };
        if bounds.start > 0 {
            indices.skip(bounds.start)?;
        }
        let emitted = select_dense(
            indices,
            ctx.sel.words(),
            ctx.sel.bit_offset() + bounds.start,
            bounds.len(),
            Some(total_selected),
            out,
        )?;
        if emitted > 0 {
            ctx.batch.valid(emitted);
        }
        let tail = total - bounds.end;
        if tail > 0 {
            indices.skip(tail)?;
        }
        return Ok(total);
    }

    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support once for this call.
        return unsafe { select_dict_runs_nullable_bmi2(ctx, indices, out, select_dense) };
    }
    select_dict_runs_nullable_with(
        ctx,
        indices,
        out,
        select_dense,
        compress_selected_to_dense_portable,
    )
}

/// Shared 64-bit word-mask dictionary selection driver for decoders that never
/// stop mid-window (`Fixed`, `Flba`, `Views`, `Dict`):
/// - Coalesces consecutive all-zero 64-bit mask words into one
///   [`HybridDecoder::skip`].
/// - Batches up to 16 consecutive non-zero mask words (1024 rows) when levels
///   are non-nullable or in an all-valid RLE run via
///   [`LevelDecoder::skip_max_runs`], unpacking keys once per chunk, iterating
///   only set bits via `trailing_zeros` (or sequentially for dense words), and
///   marking validity once per chunk.
/// - Never clones `ctx.levels` or `indices`.
pub(super) fn select_dict_indices_all(
    ctx: &mut SelectCtx<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    mut emit: impl FnMut(Option<u32>) -> Result<()>,
) -> Result<usize> {
    const CHUNK_WORDS: usize = 16;

    let total = ctx.sel.len();
    let mut pos = 0usize;
    while pos < total {
        let mut zero_rows = 0usize;
        while pos + zero_rows < total {
            let (w, width) = ctx.sel.word_at(pos + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += width;
        }
        if zero_rows > 0 {
            let valid = if ctx.nullable {
                ctx.levels.count_max(zero_rows)?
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

        let mut words = [(0u64, 0usize); CHUNK_WORDS];
        let mut n_words = 0usize;
        let mut chunk_rows = 0usize;
        while n_words < CHUNK_WORDS && pos + chunk_rows < total {
            let (w, width) = ctx.sel.word_at(pos + chunk_rows);
            if w == 0 {
                break;
            }
            words[n_words] = (w, width);
            n_words += 1;
            chunk_rows += width;
        }
        debug_assert!(n_words > 0 && chunk_rows > 0);

        let all_valid_rows = if ctx.nullable {
            ctx.levels.skip_max_runs(chunk_rows)?
        } else {
            chunk_rows
        };

        if all_valid_rows > 0 {
            ctx.scratch_keys.clear();
            indices.decode_checked(all_valid_rows, dict_len as u32, ctx.scratch_keys)?;
            let mut base = 0usize;
            let mut rem_rows = all_valid_rows;
            let mut emitted = 0usize;
            for &(w, width) in &words[..n_words] {
                if rem_rows == 0 {
                    break;
                }
                let take = width.min(rem_rows);
                let full_mask = low_bits(take as u32);
                let mut bits = w & full_mask;
                if bits == full_mask {
                    for &k in &ctx.scratch_keys[base..base + take] {
                        emit(Some(k))?;
                    }
                    emitted += take;
                } else {
                    emitted += bits.count_ones() as usize;
                    while bits != 0 {
                        let i = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        emit(Some(ctx.scratch_keys[base + i]))?;
                    }
                }
                base += take;
                rem_rows -= take;
            }
            if emitted > 0 {
                ctx.batch.valid(emitted);
            }
            pos += all_valid_rows;
            continue;
        }

        // Nullable column with bit-packed levels or nulls starting at `pos`:
        // handle one 64-row word.
        let (w, width) = words[0];
        ctx.scratch.truncate(0);
        let nulls = ctx.levels.decode_validity(width, ctx.scratch)?;
        let full_mask = low_bits(width as u32);
        let v_word = if nulls == 0 {
            full_mask
        } else if nulls == width {
            0
        } else {
            read_u64_le(ctx.scratch.as_slice(), 0) & full_mask
        };
        let valid = v_word.count_ones() as usize;
        let sel_valid = w & v_word;
        if sel_valid == 0 {
            if valid > 0 {
                indices.skip(valid)?;
            }
            let sel_count = w.count_ones() as usize;
            for _ in 0..sel_count {
                emit(None)?;
            }
            ctx.batch.null(sel_count);
            pos += width;
            continue;
        }

        ctx.scratch_keys.clear();
        indices.decode_checked(valid, dict_len as u32, ctx.scratch_keys)?;

        if v_word == full_mask {
            let emitted = w.count_ones() as usize;
            if w == full_mask {
                for &k in &ctx.scratch_keys[..width] {
                    emit(Some(k))?;
                }
            } else {
                let mut bits = w;
                while bits != 0 {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    emit(Some(ctx.scratch_keys[i]))?;
                }
            }
            ctx.batch.valid(emitted);
        } else {
            let mut val_idx = 0usize;
            for row_in_word in 0..width {
                let bit = 1u64 << row_in_word;
                let is_valid = (v_word & bit) != 0;
                if (w & bit) != 0 {
                    if is_valid {
                        emit(Some(ctx.scratch_keys[val_idx]))?;
                    } else {
                        emit(None)?;
                    }
                    ctx.batch.push_valid(is_valid);
                }
                if is_valid {
                    val_idx += 1;
                }
            }
        }
        pos += width;
    }
    Ok(total)
}

/// Shared 64-bit word-mask dictionary selection driver:
/// - Coalesces consecutive all-zero 64-bit mask words into one
///   [`HybridDecoder::skip`].
/// - For non-zero mask words, decodes validity, skips keys when all selected
///   rows in the word are null, otherwise unpacks at most 64 keys and invokes
///   `emit` only for selected rows.
/// - Rewinds `ctx.levels` and `indices` to the exact row if `emit` returns
///   [`DictEmit::Stop`].
pub(super) fn select_dict_indices(
    ctx: &mut SelectCtx<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    mut emit: impl FnMut(Option<u32>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = ctx.sel.len();
    let mut pos = 0usize;
    while pos < total {
        let mut zero_rows = 0usize;
        while pos + zero_rows < total {
            let (w, width) = ctx.sel.word_at(pos + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += width;
        }
        if zero_rows > 0 {
            let valid = if ctx.nullable {
                ctx.levels.count_max(zero_rows)?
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

        let (w, width) = ctx.sel.word_at(pos);
        debug_assert!(w != 0 && width > 0);
        let full_mask = low_bits(width as u32);
        let saved_levels = ctx.nullable.then(|| ctx.levels.clone());
        let v_word = if ctx.nullable {
            ctx.scratch.truncate(0);
            let nulls = ctx.levels.decode_validity(width, ctx.scratch)?;
            if nulls == 0 {
                full_mask
            } else if nulls == width {
                0
            } else {
                read_u64_le(ctx.scratch.as_slice(), 0) & full_mask
            }
        } else {
            full_mask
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
            ctx.batch.null(sel_count);
            pos += width;
            continue;
        }

        let saved_indices = indices.clone();
        ctx.scratch_keys.clear();
        indices.decode_checked(valid, dict_len as u32, ctx.scratch_keys)?;

        if v_word == full_mask {
            let mut bits = w;
            let mut emitted = 0usize;
            while bits != 0 {
                let row_in_word = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                match emit(Some(ctx.scratch_keys[row_in_word]))? {
                    DictEmit::Continue => {
                        emitted += 1;
                    }
                    DictEmit::Stop => {
                        if emitted > 0 {
                            ctx.batch.valid(emitted);
                        }
                        if let Some(mut sl) = saved_levels {
                            if row_in_word > 0 {
                                sl.skip(row_in_word)?;
                            }
                            *ctx.levels = sl;
                        }
                        let mut si = saved_indices;
                        if row_in_word > 0 {
                            si.skip(row_in_word)?;
                        }
                        *indices = si;
                        return Ok(pos + row_in_word);
                    }
                }
            }
            ctx.batch.valid(emitted);
        } else {
            let mut val_idx = 0usize;
            let mut row_in_word = 0usize;
            while row_in_word < width {
                let bit = 1u64 << row_in_word;
                let is_valid = (v_word & bit) != 0;
                if (w & bit) != 0 {
                    let key = if is_valid {
                        Some(ctx.scratch_keys[val_idx])
                    } else {
                        None
                    };
                    match emit(key)? {
                        DictEmit::Continue => {
                            ctx.batch.push_valid(is_valid);
                        }
                        DictEmit::Stop => {
                            if let Some(mut sl) = saved_levels {
                                if row_in_word > 0 {
                                    sl.skip(row_in_word)?;
                                }
                                *ctx.levels = sl;
                            }
                            let mut si = saved_indices;
                            if val_idx > 0 {
                                si.skip(val_idx)?;
                            }
                            *indices = si;
                            return Ok(pos + row_in_word);
                        }
                    }
                }
                if is_valid {
                    val_idx += 1;
                }
                row_in_word += 1;
            }
        }
        pos += width;
    }
    Ok(total)
}

/// The value decoder of a leaf read as `Null`: its levels count, its values
/// are never decoded.
pub(super) struct NullValues;

impl ValueDecoder for NullValues {
    type Dict = ();
    type Encoded<'a> = ();
    type Other<'a> = ();

    fn encoded(
        &self,
        _encoding: Encoding,
        _section: &[u8],
        _dictionary: DictionaryCtx<'_>,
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
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        Ok(n)
    }

    fn spaced(
        &mut self,
        _values: &mut Values<'_, (), ()>,
        _page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        Ok(slots.len)
    }

    fn nulls(&mut self, _n: usize) -> Result<()> {
        Ok(())
    }

    fn skip(&mut self, _values: &mut Values<'_, (), ()>, _n: usize) -> Result<()> {
        Ok(())
    }

    fn finish_ir(&mut self, len: usize, _nulls: Option<IrNulls>) -> Result<IrColumn> {
        Ok(IrColumn::new(ColumnData::Null, 0, len, None)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn compress_selected_to_dense_matches_bit_by_bit() {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "bmi2")]
        unsafe fn compress_bmi2(sel: u64, valid: u64) -> u64 {
            std::arch::x86_64::_pext_u64(sel, valid)
        }

        let cases = [
            (0u64, 0u64),
            (u64::MAX, u64::MAX),
            (0b10011, 0b10110),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
            (0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00),
            (0x8000_0000_0000_0001, 0x8000_0000_0000_0001),
            (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        ];
        for (sel, valid) in cases {
            let mut expected = 0u64;
            let mut d = 0u32;
            for bit in 0..64 {
                if (valid >> bit) & 1 != 0 {
                    if (sel >> bit) & 1 != 0 {
                        expected |= 1u64 << d;
                    }
                    d += 1;
                }
            }
            assert_eq!(
                compress_selected_to_dense_portable(sel, valid),
                expected,
                "portable sel={sel:#x} valid={valid:#x}"
            );
            #[cfg(target_arch = "x86_64")]
            if par1_kernel::cpu::has_fast_bmi2() {
                // SAFETY: `has_fast_bmi2()` verified BMI2 support.
                assert_eq!(
                    unsafe { compress_bmi2(sel, valid) },
                    expected,
                    "bmi2 sel={sel:#x} valid={valid:#x}"
                );
            }
        }
    }
}
