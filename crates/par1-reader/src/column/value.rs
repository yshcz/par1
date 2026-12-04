//! Shared value-decoding contract ([`ValueDecoder`]) and page value-stream
//! types shared by [`super::flat_leaf`] and [`super::nested_leaf`].

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow_schema::DataType;
use par1_arrow::convert::ArrowColumnConverter;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::Mask;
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

use super::flat_leaf::DictEvalState;
use super::page::{DataHeader, DictionaryHeader, Page, PageBuffer, Pages};
use crate::selection::MaskSlice;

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
pub(super) struct Dictionary<D> {
    pub(super) pending: Option<DictionaryHeader>,
    pub(super) decoded: Option<Arc<D>>,
    pub(super) eval: Option<DictEvalState>,
    /// Set once dictionary pre-evaluation is permanently disabled for this
    /// chunk (for example budget exceeded, overflow, or lossy entries).
    pub(super) eval_disabled: bool,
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
/// `encoding`, for `decoder`: PLAIN, the decoder's other encoding, with the
/// chunk's dictionary decoded from `pages` if it needs it, or a DELTA
/// encoding or BYTE_STREAM_SPLIT.
pub(super) fn values_of<'a, F: ValueDecoder>(
    decoder: &F,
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

/// The dictionary of a chunk, for a value decoder that builds the decoder
/// of a dictionary-encoded page: see [`Self::get`].
pub(super) struct DictionaryCtx<'c, D> {
    dictionary: &'c mut Dictionary<D>,
    pages: &'c mut Pages,
}

impl<'c, D> DictionaryCtx<'c, D> {
    /// The pages of this context with `dictionary` in place of the chunk's,
    /// for a decoder that hands a page in an encoding that is not the
    /// dictionary to the decoder it wraps.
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
    pub(super) fn get(
        self,
        decode: impl FnOnce(&PageBuffer, usize) -> Result<D>,
    ) -> Result<Arc<D>> {
        if let Some(dict) = &self.dictionary.decoded {
            return Ok(Arc::clone(dict));
        }
        if let Some(eval) = self.dictionary.eval.as_mut()
            && let Some((body, len)) = eval.take_body()
        {
            let dict = Arc::new(decode(&body, len)?);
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

/// The [`ValueDecoder::encoded`] of a decoder whose other encoding is the
/// dictionary: the indices of a page in `encoding` `PLAIN_DICTIONARY` or
/// `RLE_DICTIONARY` in `section`, with the dictionary, which `decode`
/// decodes from the dictionary page; `None` for another encoding.
pub(super) fn indices<'a, D>(
    encoding: Encoding,
    section: &'a [u8],
    dictionary: DictionaryCtx<'_, D>,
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

/// Takes the packed bits as an Arrow buffer without copying them.
/// Moves an Arrow validity buffer into IR while leaf callers still use Arrow.
pub(super) fn native_nulls(nulls: Option<NullBuffer>) -> Result<Option<par1_ir::IrNulls>> {
    nulls
        .map(|nulls| {
            let (offset, len, count) = (nulls.offset(), nulls.len(), nulls.null_count());
            let bits = bytes::Bytes::from(nulls.into_inner().into_inner());
            Ok(par1_ir::IrNulls::new(
                par1_ir::column::Values::Shared(bits.into()),
                offset,
                len,
                Some(count),
            )?)
        })
        .transpose()
}

pub(super) fn finish_bits(bits: BitBufferBuilder) -> BooleanBuffer {
    let (bytes, len) = bits.finish();
    BooleanBuffer::new(Buffer::from_vec(bytes), 0, len)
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

    pub(super) fn take(&mut self) -> (usize, Option<NullBuffer>) {
        let len = std::mem::take(&mut self.len);
        let nulls = std::mem::take(&mut self.nulls);
        let validity = self.validity.take().map(|b| {
            let b = finish_bits(b);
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

    /// The Arrow type of columns returned by this decoder's native finish.
    fn arrow_type(&self) -> DataType;

    /// Adapts a completed column to the existing Arrow read interface.
    fn adapt(&mut self, column: IrColumn) -> Result<ArrayRef> {
        // SAFETY: implementations finish checked values and offsets into
        // columns of the declared layout, with matching validity.
        unsafe { ArrowColumnConverter::new(self.arrow_type()).convert_trusted(column) }
    }

    /// Takes the batch of `len` slots, leaving the buffers empty.
    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn>;

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let column = self.finish_ir(len, native_nulls(nulls)?)?;
        self.adapt(column)
    }

    fn dictionary_array(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(ArrayRef, Option<Lossy>)>> {
        self.dictionary_column(body, n)?
            .map(|(column, lossy)| Ok((self.adapt(column)?, lossy)))
            .transpose()
    }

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

    /// Finishes a selective batch (e.g. compacting sparse byte-view buffers).
    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        self.finish_ir(len, nulls)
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
        let saved_levels = ctx.nullable.then(|| ctx.levels.clone());
        let v_word = if ctx.nullable {
            ctx.scratch.truncate(0);
            let nulls = ctx.levels.decode_validity(width, ctx.scratch)?;
            if nulls == 0 {
                low_bits(width as u32)
            } else if nulls == width {
                0
            } else {
                read_u64_le(ctx.scratch.as_slice(), 0) & low_bits(width as u32)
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
            ctx.batch.null(sel_count);
            pos += width;
            continue;
        }

        let saved_indices = indices.clone();
        ctx.scratch_keys.clear();
        indices.decode_checked(valid, dict_len as u32, ctx.scratch_keys)?;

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
        _dictionary: DictionaryCtx<'_, ()>,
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

    fn arrow_type(&self) -> DataType {
        DataType::Null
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
}
