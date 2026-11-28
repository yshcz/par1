//! The driver of a column chunk read: pages, levels and validity, generic
//! over the [`Family`] that decodes the values into the batch's buffers.

use arrow_array::{ArrayRef, NullArray};
use arrow_buffer::bit_chunk_iterator::{BitChunks, UnalignedBitChunk};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, RleBoolDecoder};
use par1_kernel::spread::Validity;

use super::page::{Kind, PageInfo, Pages};

/// The values section of a data page, by its encoding, with the position of
/// the next value.
///
/// The DELTA encodings and BYTE_STREAM_SPLIT become variants here, and
/// methods of [`Family`] that decode them.
pub(super) enum Values<'a> {
    /// PLAIN values from byte `pos` of `data` (from bit `pos` for booleans).
    Plain { data: &'a [u8], pos: usize },
    /// Dictionary indices (`RLE_DICTIONARY` and `PLAIN_DICTIONARY`).
    Dictionary(HybridDecoder<'a>),
    /// `RLE` booleans.
    Rle(RleBoolDecoder<'a>),
}

impl Values<'_> {
    /// The PLAIN bytes from the position on.
    pub(super) fn rest(data: &[u8], pos: usize) -> &[u8] {
        data.get(pos..).unwrap_or_default()
    }
}

/// The error of a family handed values in an encoding it cannot decode,
/// which [`Chunk`] does not do.
#[cold]
pub(super) fn wrong_encoding(what: &str) -> ParquetError {
    ParquetError::General(format!(
        "{what} values in an encoding the column cannot have"
    ))
}

/// The error of dictionary indices without a decoded dictionary, which
/// [`Chunk`] does not do.
#[cold]
pub(super) fn no_dictionary() -> ParquetError {
    ParquetError::General("dictionary indices without a dictionary".to_string())
}

/// The page that values come from.
pub(super) struct PageCtx<'a> {
    /// The body of the page, levels included.
    pub(super) buffer: &'a Buffer,
    /// Where the values section starts in `buffer`.
    pub(super) values_start: usize,
    /// A number unique to the page among the pages of the chunk.
    pub(super) id: u64,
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
    /// The decoded dictionary page.
    type Dict: Send + 'static;

    /// Whether the dictionary encodings are valid for the column.
    const DICTIONARY: bool = true;
    /// Whether `RLE` is a valid value encoding (booleans).
    const RLE: bool = false;

    /// Decodes the `n` PLAIN entries of the dictionary page `page`.
    fn dictionary(&self, page: &Buffer, n: usize) -> Result<Self::Dict>;

    /// Reserves room for `rows` more slots.
    fn reserve(&mut self, rows: usize) -> Result<()>;

    /// Appends `n` slots of the next `n` values; returns how many it took,
    /// fewer than `n` only if 32-bit offsets would overflow, with exactly
    /// those values consumed.
    fn dense(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Self::Dict>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize>;

    /// Appends one slot per slot of `slots`, with the next value at a valid
    /// slot; returns how many slots it took, fewer than `slots.len` only if
    /// 32-bit offsets would overflow, with exactly their values consumed.
    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Self::Dict>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize>;

    /// Appends `n` null slots.
    fn nulls(&mut self, n: usize) -> Result<()>;

    /// Skips the next `n` values.
    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()>;

    /// Takes the batch of `len` slots as an array, leaving the buffers empty.
    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef>;
}

/// The operations of a column chunk reader, whatever its family.
pub(super) trait ChunkDecode: Send {
    fn read(&mut self, n: usize) -> Result<ArrayRef>;
    fn skip(&mut self, n: usize) -> Result<usize>;
    fn rows_left(&self) -> u64;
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
struct DataPage {
    /// The definition levels (none, at maximum level 0).
    levels: LevelDecoder<'static>,
    values: Values<'static>,
    /// The levels (rows: the column is flat) of the page not read yet.
    rows_left: usize,
    values_start: usize,
    id: u64,
    buffer: Buffer,
}

/// The validity of the batch being built, made only once a null comes.
#[derive(Default)]
struct Batch {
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

    fn valid(&mut self, n: usize) {
        if let Some(v) = &mut self.validity {
            v.append_n(n, true);
        }
        self.len += n;
    }

    fn null(&mut self, n: usize) {
        self.validity().append_n(n, false);
        self.nulls += n;
        self.len += n;
    }

    /// Appends the first `rows` bits of `bits`, of which `valid` are set.
    fn bits(&mut self, bits: &[u8], rows: usize, valid: usize) {
        if valid == rows {
            self.valid(rows);
            return;
        }
        self.validity().append_packed_range(0..rows, bits);
        self.nulls += rows - valid;
        self.len += rows;
    }

    fn take(&mut self) -> (usize, Option<NullBuffer>) {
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
const MAX_RESERVE: usize = 1 << 16;

/// The reader of a flat column chunk whose values `F` decodes.
pub(super) struct Chunk<F: Family> {
    pages: Pages,
    family: F,
    /// Whether the maximum definition level is 1 (else 0).
    nullable: bool,
    dictionary: Option<F::Dict>,
    /// The dictionary page, decoded when a dictionary-encoded page is first
    /// decoded (pages that are only skipped do not need it).
    pending: Option<PageInfo>,
    page: Option<DataPage>,
    next_id: u64,
    /// The validity of the levels being decoded, reused.
    scratch: BooleanBufferBuilder,
    batch: Batch,
    /// The rows of the chunk not read or skipped yet, per the footer.
    rows_left: u64,
    failed: bool,
}

impl<F: Family> Chunk<F> {
    pub(super) fn new(pages: Pages, rows: u64, nullable: bool, family: F) -> Self {
        Self {
            pages,
            family,
            nullable,
            dictionary: None,
            pending: None,
            page: None,
            next_id: 0,
            scratch: BooleanBufferBuilder::new(0),
            batch: Batch::default(),
            rows_left: rows,
            failed: false,
        }
    }

    /// The header of the next data page, keeping a dictionary page before it
    /// for later.
    fn next_data_page(&mut self) -> Result<Option<PageInfo>> {
        while let Some(info) = self.pages.next()? {
            if let Kind::Dictionary { .. } = info.kind {
                self.pending = Some(info);
                continue;
            }
            return Ok(Some(info));
        }
        Ok(None)
    }

    /// Makes the data page `info` the current page.
    fn load(&mut self, info: &PageInfo) -> Result<()> {
        self.page = None;
        let buffer = self.pages.body(info)?;
        // SAFETY: see `DataPage`: `buffer` moves into the `DataPage` that
        // holds every decoder built from `data`
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let max_def = u8::from(self.nullable);

        let (rows, encoding, levels, values_start) = match info.kind {
            Kind::V1 {
                num_values,
                encoding,
                def_level_encoding,
            } => {
                let rows = num_values as usize;
                let level_encoding = match max_def {
                    0 => Encoding::RLE,
                    _ => def_level_encoding.encoding()?,
                };
                let (levels, rest) = LevelDecoder::v1(level_encoding, data, max_def, rows)?;
                (rows, encoding, levels, data.len() - rest.len())
            }
            Kind::V2 {
                num_values,
                encoding,
                rep_levels_len,
                def_levels_len,
                ..
            } => {
                let end = rep_levels_len.checked_add(def_levels_len);
                let Some(def) = end.and_then(|end| data.get(rep_levels_len..end)) else {
                    return Err(ParquetError::EOF(format!(
                        "levels of {rep_levels_len} and {def_levels_len} bytes overrun a page of {} bytes",
                        data.len()
                    )));
                };
                let levels = LevelDecoder::rle(def, max_def)?;
                (
                    num_values as usize,
                    encoding,
                    levels,
                    rep_levels_len + def_levels_len,
                )
            }
            Kind::Dictionary { .. } => {
                return Err(ParquetError::General(
                    "a dictionary page is not a data page".to_string(),
                ));
            }
        };

        let section = data.get(values_start..).unwrap_or_default();
        let values = match encoding.encoding()? {
            Encoding::PLAIN => Values::Plain {
                data: section,
                pos: 0,
            },
            Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY if F::DICTIONARY => {
                if self.dictionary.is_none() && self.pending.is_none() {
                    return Err(ParquetError::General(
                        "dictionary-encoded data page in a column chunk without a dictionary page"
                            .to_string(),
                    ));
                }
                Values::Dictionary(HybridDecoder::dictionary_indices(section)?)
            }
            // A page of nulls only may have no values at all, not even the
            // length of the runs
            Encoding::RLE if F::RLE => Values::Rle(RleBoolDecoder::new(match section {
                [] => &[0; 4],
                s => s,
            })?),
            e @ (Encoding::DELTA_BINARY_PACKED
            | Encoding::DELTA_LENGTH_BYTE_ARRAY
            | Encoding::DELTA_BYTE_ARRAY
            | Encoding::BYTE_STREAM_SPLIT) => {
                return crate::nyi(format_args!("Decoding {e} pages"));
            }
            e => {
                return Err(ParquetError::General(format!(
                    "{e} is not a valid encoding of the values of this column"
                )));
            }
        };

        let id = self.next_id;
        self.next_id += 1;
        self.page = Some(DataPage {
            levels,
            values,
            rows_left: rows,
            values_start,
            id,
            buffer,
        });
        Ok(())
    }

    /// Decodes the dictionary page, if it is not decoded yet.
    fn ensure_dictionary(&mut self) -> Result<()> {
        if self.dictionary.is_some() {
            return Ok(());
        }
        let Some(info) = self.pending.take() else {
            return Err(no_dictionary());
        };
        let Kind::Dictionary {
            num_values,
            encoding,
        } = info.kind
        else {
            return Err(no_dictionary());
        };
        match encoding.encoding()? {
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY => {}
            e => {
                return Err(ParquetError::General(format!(
                    "dictionary page in {e}, not PLAIN"
                )));
            }
        }
        let buffer = self.pages.body(&info)?;
        self.dictionary = Some(self.family.dictionary(&buffer, num_values as usize)?);
        Ok(())
    }

    /// Reads `want` rows, at most those left in the current page, and
    /// returns how many it read: fewer only if offsets would overflow.
    fn read_page(&mut self, want: usize) -> Result<usize> {
        if self
            .page
            .as_ref()
            .is_some_and(|p| matches!(p.values, Values::Dictionary(_)))
        {
            self.ensure_dictionary()?;
        }

        let Self {
            page,
            family,
            dictionary,
            scratch,
            batch,
            nullable,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(0);
        };
        let ctx = PageCtx {
            buffer: &page.buffer,
            values_start: page.values_start,
            id: page.id,
        };
        let dict = dictionary.as_ref();

        if !*nullable {
            let t = family.dense(&mut page.values, dict, &ctx, want)?;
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
            let t = family.dense(&mut page.values, dict, &ctx, m)?;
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

        let saved = page.levels.clone();
        scratch.truncate(0);
        let nulls = page.levels.decode_validity(rest, scratch)?;
        let valid = rest - nulls;
        let rows = if nulls == 0 {
            family.dense(&mut page.values, dict, &ctx, rest)?
        } else if valid == 0 {
            family.nulls(rest)?;
            rest
        } else {
            let slots = Slots {
                bits: scratch.as_slice(),
                len: rest,
                valid,
            };
            family.spaced(&mut page.values, dict, &ctx, &slots)?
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
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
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
                    Some(info) => self.load(&info)?,
                    None => break,
                }
                continue;
            }

            let want = (n - done).min(page_rows);
            let got = self.read_page(want)?;
            done += got;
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
                let Some(info) = self.next_data_page()? else {
                    break;
                };
                let rows = info.num_values() as usize;
                // A page entirely skipped is not decompressed
                if rows <= n - done {
                    done += rows;
                } else {
                    self.load(&info)?;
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
        }

        self.rows_left -= done as u64;
        Ok(done)
    }

    /// Runs `f`, and fails every call after one that failed: an error
    /// leaves the decoders at unspecified positions.
    fn guard<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.failed {
            return Err(ParquetError::General(
                "column chunk reader used after an error".to_string(),
            ));
        }
        let r = f(self);
        if r.is_err() {
            self.failed = true;
        }
        r
    }
}

impl<F: Family> ChunkDecode for Chunk<F> {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        self.guard(|c| c.read_rows(n))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|c| c.skip_rows(n))
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }
}

/// The reader of a column read as `Null`: it counts rows, and decompresses
/// and decodes nothing.
pub(super) struct NullChunk {
    pages: Pages,
    page_rows: usize,
    rows_left: u64,
}

impl NullChunk {
    pub(super) fn new(pages: Pages, rows: u64) -> Self {
        Self {
            pages,
            page_rows: 0,
            rows_left: rows,
        }
    }
}

impl ChunkDecode for NullChunk {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let rows = self.skip(n)?;
        Ok(std::sync::Arc::new(NullArray::new(rows)))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut done = 0;
        while done < n {
            if self.page_rows == 0 {
                match self.pages.next()? {
                    Some(info) if matches!(info.kind, Kind::Dictionary { .. }) => {}
                    Some(info) => self.page_rows = info.num_values() as usize,
                    None => break,
                }
                continue;
            }
            let k = (n - done).min(self.page_rows);
            self.page_rows -= k;
            done += k;
        }
        self.rows_left -= done as u64;
        Ok(done)
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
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
