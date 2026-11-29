//! The driver of a column chunk read: pages, levels and validity, generic
//! over the [`Family`] that decodes the values into the batch's buffers.

use std::sync::Arc;

use arrow_array::{ArrayRef, NullArray};
use arrow_buffer::bit_chunk_iterator::{BitChunks, UnalignedBitChunk};
use arrow_buffer::{BooleanBufferBuilder, Buffer, MutableBuffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_kernel::byte_stream_split::ByteStreamSplitDecoder;
use par1_kernel::delta::{
    DeltaBitPackDecoder, DeltaByteArrayDecoder, DeltaLengthDecoder, DeltaValue,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::Validity;

use super::page::{DataHeader, DataKind, DictionaryHeader, Page, PageMetrics, Pages, SparsePage};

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

/// The dictionary page of a chunk: its header until a dictionary-encoded
/// data page is loaded, then its entries, shared by the pages that use it.
pub(super) struct Dictionary<D> {
    pending: Option<DictionaryHeader>,
    decoded: Option<Arc<D>>,
}

impl<D> Dictionary<D> {
    /// The dictionary of a chunk before its first page.
    pub(super) fn new() -> Self {
        Self {
            pending: None,
            decoded: None,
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
        let Some(header) = self.dictionary.pending.take() else {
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
        let dict = Arc::new(decode(&body, header.num_values as usize)?);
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
}

/// The operations of a column chunk reader, whatever its family.
pub(super) trait ChunkDecode: Send {
    fn read(&mut self, n: usize) -> Result<ArrayRef>;
    fn skip(&mut self, n: usize) -> Result<usize>;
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
    buffer: Buffer,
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
    next_id: u64,
    /// The validity of the levels being decoded, reused.
    scratch: BooleanBufferBuilder,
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
            next_id: 0,
            scratch: BooleanBufferBuilder::new(0),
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

    /// Makes the data page `header` the current page.
    fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: see `DataPage`: `buffer` moves into the `DataPage` that
        // holds every decoder built from `data`
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let max_def = u8::from(self.nullable);

        let (levels, values_start) = match header.kind {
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
                (levels, data.len() - rest.len())
            }
            DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } => {
                let (_, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
                (LevelDecoder::rle(def, max_def)?, end)
            }
        };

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
        self.family.finish(len, nulls)
    }

    fn skip_rows(&mut self, n: usize) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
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
}

impl<F: Family> ChunkDecode for Chunk<F> {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        self.read_rows(n)
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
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
        self.page.as_ref().map(|p| p.buffer.as_ptr() as usize)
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

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.advance(n, true)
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
}
