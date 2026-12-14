//! Columns read as Arrow dictionaries: the family [`DictFamily`], which
//! wraps the family of the dictionary's value type.
//!
//! # Dictionary-encoded pages
//!
//! The indices of a dictionary-encoded page are the keys of the batch,
//! unpacked straight into the key buffer in the key's width and checked
//! against the length of the dictionary with one maximum per call
//! (`par1_kernel::dict::keys`); no value is gathered. The values of the
//! dictionary are decoded from the dictionary page once per chunk, by the
//! inner family as a page of PLAIN values (with its conversions and checks),
//! the first time a page selects from it, and every batch of the chunk
//! shares that array.
//!
//! A dictionary of more values than the key type indexes (300 values for
//! `Int8` keys) is read through its indices instead: a batch's dictionary is
//! then the values its indices select, so that it fails only if they are
//! more than the keys index (arrow-rs fails on such a dictionary page for
//! byte arrays, and builds the batch's dictionary from its values for the
//! other types). So is a dictionary with entries that a read must not
//! return (`super::Lossy`), whose indices are checked against them:
//! the batch fails only if a row selects one.
//!
//! # Other pages
//!
//! PLAIN, DELTA and BYTE_STREAM_SPLIT pages (a chunk falls back to them
//! when its dictionary grows too large) are decoded by the inner family as
//! for a column without a dictionary, and the batch's dictionary is built
//! from those values with the interners of `par1_kernel::dict`: its values
//! are the distinct values of the valid slots, in the order they first
//! occur. More distinct values than the keys index is an error, never a
//! key that wraps.
//!
//! # Batches
//!
//! A batch holds the slots of one kind of page: keys of one dictionary, or
//! values. A flat column ends the batch where the kind changes (a read may
//! return fewer rows than asked for); a leaf of a nested field, whose reads
//! hold the rows they are asked for, ends a segment of slots there instead
//! and builds the batch's dictionary as segments end ([`Segments`]). A
//! segment of keys or indices is never expanded to a value per slot: its
//! indices are renumbered and each entry of the dictionary they select is
//! interned once into the batch's dictionary, as are the values of a
//! segment of other pages; the batch's slots hold ids of that dictionary.
//! The slots of a required leaf under a null struct, valid in its array but
//! without a value, take key 0 and add no value to that dictionary, but the
//! default of the value type when it would be empty.
//!
//! # Memory
//!
//! What a slot holds while its batch is built is a few integers (its key,
//! its index or id, the id it is renumbered to) and, for a slot of other
//! pages, its value: never a copy of a dictionary's value. A distinct value
//! adds its copy in the batch's dictionary and its share of the interner.
//! `crate::nested` estimates a slot of a dictionary leaf at all of it.
//! Every buffer whose length a count of the file chooses is reserved
//! fallibly, and the arrays of values built here are sized before they are
//! filled.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::UnalignedBitChunk;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values as Storage};
use par1_ir::schema::DataType as IrType;
use par1_ir::{IrColumn, IrNulls, Mask};
use par1_kernel::dict::keys::{Key, decode_keys};
use par1_kernel::dict::{ByteDictionary, FixedDictionary};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_in_place;

use super::dict_filter::DictSelectCtl;
use crate::gather::{
    Span, gather as gather_spans, null_count, reinterpret_values, values_scalar_bytes,
};
use crate::page::{PageBuffer, Pages};

use super::{
    DecodeCtl, DictCtl, Dictionary, DynValueDecoder, ErasedValues, Indices, Lossy, MaskedStep,
    PageCtl, SelectCtl, Slots, ValueMask, indices, known, select_dict_indices_all,
};

/// The dictionary page of a chunk: its PLAIN body and number of values, and
/// its values once a page selects from them.
pub(crate) struct DictPage {
    body: PageBuffer,
    len: usize,
    values: OnceLock<DictValues>,
}

/// The values of a dictionary page as an array, and the entries a read must
/// not return.
struct DictValues {
    array: Arc<IrColumn>,
    lossy: Option<Lossy>,
}

impl DictPage {
    /// Checks that no index of `indices` selects an entry that a read must
    /// not return.
    fn check(&self, indices: &[u32]) -> Result<()> {
        match self.values.get().and_then(|v| v.lossy.as_ref()) {
            Some(lossy) => lossy.check(indices),
            None => Ok(()),
        }
    }
}

/// The values section of a page of a column read as a dictionary: the
/// indices of a dictionary-encoded page, or the inner decoder's erased page
/// values.
enum DictPageValues {
    Keys(Indices<'static, DictPage>),
    Inner(ErasedValues),
}

/// Unsigned key storage shared by signed and unsigned dictionary key widths.
enum UnsignedKeys {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

/// The key buffer of a batch, stored in the unsigned integer of the key width
/// and tagged with whether the logical Arrow dictionary key type is signed.
pub(crate) struct KeyBuf {
    signed: bool,
    buf: UnsignedKeys,
}

/// `$body` with `$v` the unsigned key vector of `$keys` and `$k` its element type.
macro_rules! with_keys {
    ($keys:expr, $v:ident: $k:ident => $body:expr) => {
        match &mut $keys.buf {
            UnsignedKeys::U8($v) => {
                type $k = u8;
                $body
            }
            UnsignedKeys::U16($v) => {
                type $k = u16;
                $body
            }
            UnsignedKeys::U32($v) => {
                type $k = u32;
                $body
            }
            UnsignedKeys::U64($v) => {
                type $k = u64;
                $body
            }
        }
    };
}

macro_rules! with_keys_ref {
    ($keys:expr, $v:ident => $body:expr) => {
        match &$keys.buf {
            UnsignedKeys::U8($v) => $body,
            UnsignedKeys::U16($v) => $body,
            UnsignedKeys::U32($v) => $body,
            UnsignedKeys::U64($v) => $body,
        }
    };
}

impl KeyBuf {
    /// The buffer of keys of `key`; `None` if it is not an Arrow
    /// dictionary key type.
    pub(crate) fn new(key: &IrType) -> Option<Self> {
        use IrType as D;
        let (signed, buf) = match key {
            D::Int8 => (true, UnsignedKeys::U8(Vec::new())),
            D::Int16 => (true, UnsignedKeys::U16(Vec::new())),
            D::Int32 => (true, UnsignedKeys::U32(Vec::new())),
            D::Int64 => (true, UnsignedKeys::U64(Vec::new())),
            D::UInt8 => (false, UnsignedKeys::U8(Vec::new())),
            D::UInt16 => (false, UnsignedKeys::U16(Vec::new())),
            D::UInt32 => (false, UnsignedKeys::U32(Vec::new())),
            D::UInt64 => (false, UnsignedKeys::U64(Vec::new())),
            _ => return None,
        };
        Some(Self { signed, buf })
    }

    /// The most values a dictionary of these keys holds.
    fn entries(&self) -> u64 {
        match (self.signed, &self.buf) {
            (true, UnsignedKeys::U8(_)) => i8::ENTRIES,
            (false, UnsignedKeys::U8(_)) => u8::ENTRIES,
            (true, UnsignedKeys::U16(_)) => i16::ENTRIES,
            (false, UnsignedKeys::U16(_)) => u16::ENTRIES,
            (true, UnsignedKeys::U32(_)) => i32::ENTRIES,
            (false, UnsignedKeys::U32(_)) => u32::ENTRIES,
            (true, UnsignedKeys::U64(_)) => i64::ENTRIES,
            (false, UnsignedKeys::U64(_)) => u64::ENTRIES,
        }
    }

    fn clear(&mut self) {
        with_keys!(self, v: _K => v.clear());
    }

    #[inline(never)]
    fn reserve(&mut self, n: usize) -> Result<()> {
        with_keys!(self, v: _K => super::reserve(v, n))
    }

    /// Appends the next `n` indices of `indices` as keys of a dictionary of
    /// `len` values.
    #[inline(never)]
    fn decode(&mut self, ix: &mut Indices<'_, DictPage>, n: usize) -> Result<()> {
        let len = ix.dict.len;
        debug_assert!(len as u64 <= self.entries());
        with_keys!(self, v: _K => decode_keys(&mut ix.indices, len, n, v))
    }

    /// Appends one key per slot of `validity`: the next index of `indices`
    /// at a valid slot, 0 at a null one.
    #[inline(never)]
    fn decode_spaced(&mut self, ix: &mut Indices<'_, DictPage>, validity: &Mask<'_>) -> Result<()> {
        let len = ix.dict.len;
        debug_assert!(len as u64 <= self.entries());
        with_keys!(self, v: _K => {
            let start = v.len();
            decode_keys(&mut ix.indices, len, validity.valid_count(), v)?;
            spread_in_place(v, start, validity)
        })
    }

    /// Appends `n` keys 0, of null slots.
    #[inline(never)]
    fn nulls(&mut self, n: usize) -> Result<()> {
        with_keys!(self, v: K => {
            super::reserve(v, n)?;
            v.resize(v.len() + n, K::default());
            Ok(())
        })
    }

    /// Appends one null key (`0`).
    #[inline]
    fn push_null(&mut self) -> Result<()> {
        with_keys!(self, v: K => {
            super::reserve(v, 1)?;
            v.push(K::default());
            Ok(())
        })
    }

    /// Appends one dictionary index key (`idx < Self::entries()`).
    #[inline]
    fn push_index(&mut self, idx: u32) -> Result<()> {
        with_keys!(self, v: K => {
            super::reserve(v, 1)?;
            v.push(<K as Key>::from_index(idx));
            Ok(())
        })
    }

    /// Interns the keys into `local`, a dictionary of indices of values in
    /// `range`, appending an id per key to `ids`.
    #[inline(never)]
    fn intern(
        &self,
        local: &mut FixedDictionary<u32>,
        range: Option<(u32, u32)>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let mut block = [0u32; BLOCK];
        with_keys_ref!(self, v => {
            for keys in v.chunks(BLOCK) {
                for (b, &k) in block.iter_mut().zip(keys) {
                    // Keys are non-negative indices of a dictionary page, of `u32`.
                    *b = k as usize as u32;
                }
                local.intern(block.get(..keys.len()).unwrap_or_default(), range, ids)?;
            }
        });
        Ok(())
    }

    /// Replaces the keys with `ids`, of at most [`Self::entries`] values.
    #[inline(never)]
    fn set(&mut self, ids: &[u32]) -> Result<()> {
        with_keys!(self, v: K => {
            v.clear();
            super::reserve(v, ids.len())?;
            v.extend(ids.iter().map(|&i| <K as Key>::from_index(i)));
        });
        Ok(())
    }

    /// Moves checked keys into a dictionary column, clearing the key buffer.
    #[inline(never)]
    fn finish(
        &mut self,
        len: usize,
        nulls: Option<IrNulls>,
        values: Arc<IrColumn>,
    ) -> Result<IrColumn> {
        let keys = match (self.signed, &mut self.buf) {
            (true, UnsignedKeys::U8(v)) => {
                C::Int8(reinterpret_values(Storage::Owned(std::mem::take(v))))
            }
            (false, UnsignedKeys::U8(v)) => C::UInt8(Storage::Owned(std::mem::take(v))),
            (true, UnsignedKeys::U16(v)) => {
                C::Int16(reinterpret_values(Storage::Owned(std::mem::take(v))))
            }
            (false, UnsignedKeys::U16(v)) => C::UInt16(Storage::Owned(std::mem::take(v))),
            (true, UnsignedKeys::U32(v)) => {
                C::Int32(reinterpret_values(Storage::Owned(std::mem::take(v))))
            }
            (false, UnsignedKeys::U32(v)) => C::UInt32(Storage::Owned(std::mem::take(v))),
            (true, UnsignedKeys::U64(v)) => {
                C::Int64(reinterpret_values(Storage::Owned(std::mem::take(v))))
            }
            (false, UnsignedKeys::U64(v)) => C::UInt64(Storage::Owned(std::mem::take(v))),
        };
        let keys = Box::new(IrColumn::new(keys, 0, len, nulls)?);
        let column = IrColumn::new(C::Dictionary { keys, values }, 0, len, None)?;
        debug_assert!(
            column.nulls().is_none(),
            "dictionary validity lives on its keys"
        );
        Ok(column)
    }
}

/// What the slots of the batch since its last change of kind are, once
/// they are of a kind (before, they are nulls only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Keys of the dictionary of the batch.
    Keys,
    /// Indices of the dictionary of the batch, which holds more values than
    /// the keys index, or values that a read must not return: the batch's
    /// dictionary is the values its indices select.
    Indices,
    /// Values of the inner family.
    Values,
}

/// A column read as an Arrow dictionary whose values `inner` decodes: see the
/// [module documentation](self).
pub(crate) struct DictFamily {
    inner: Box<dyn DynValueDecoder>,
    keys: KeyBuf,
    indices: Vec<u32>,
    /// The kind of the slots since the last change, `None` while they are
    /// nulls only.
    kind: Option<Kind>,
    /// The dictionary page of the keys or indices of the batch, and its
    /// values.
    dict: Option<(Arc<DictPage>, Arc<IrColumn>)>,
    /// The slots of the batch, and those before its current kind.
    len: usize,
    start: usize,
    /// The null slots while the batch has no kind.
    nulls: usize,
    /// The dictionary of the slots before the current kind, for a leaf.
    segments: Segments,
    /// Whether a batch ends where the kind of page changes: a flat column.
    short_reads: bool,
    /// For a leaf, once a slot of the batch is null, which slots are: the
    /// slots of a required leaf under a null struct are valid in its array,
    /// which has no validity, but hold no value.
    slots: Option<BitBufferBuilder>,
    /// The slots to reserve room for once the kind of the batch is known.
    reserve: usize,
    value_type: IrType,
    /// The column and the target, for errors.
    what: Arc<str>,
    interner: Interner,
}

impl DictFamily {
    /// The family of a column read as a dictionary of the keys of `keys`
    /// whose values `inner` decodes into arrays of `value_type`; with
    /// `short_reads`, a batch ends where the kind of page changes.
    pub(crate) fn new(
        inner: Box<dyn DynValueDecoder>,
        keys: KeyBuf,
        value_type: IrType,
        short_reads: bool,
        what: Arc<str>,
    ) -> Self {
        Self {
            inner,
            keys,
            indices: Vec::new(),
            kind: None,
            dict: None,
            len: 0,
            start: 0,
            nulls: 0,
            segments: Segments::default(),
            short_reads,
            slots: None,
            reserve: 0,
            value_type,
            what,
            interner: Interner::default(),
        }
    }

    /// The values of `dict`, decoded the first time by the inner family,
    /// which holds no slot then (see [`Self::enter_dict`]).
    fn dict_values<'d>(&mut self, dict: &'d DictPage) -> Result<&'d DictValues> {
        if let Some(values) = dict.values.get() {
            return Ok(values);
        }
        let Some((array, lossy)) = self.inner.dictionary_column(&dict.body, dict.len)? else {
            return Err(ParquetError::General(format!(
                "{}: the {} values of the dictionary page do not fit one array",
                self.what, dict.len
            )));
        };
        Ok(dict.values.get_or_init(|| {
            let array = array.into_shared();
            debug_assert!(array.clone_shared().is_ok());
            DictValues {
                array: Arc::new(array),
                lossy,
            }
        }))
    }

    /// Ends the slots of the current kind: `false` if the batch must end
    /// there (a flat column), else they become a segment of values.
    fn leave(&mut self) -> Result<bool> {
        if self.kind.is_none() {
            return Ok(true);
        }
        if self.short_reads {
            return Ok(false);
        }
        self.close_segment()?;
        Ok(true)
    }

    /// Makes the next slots keys (or indices) of the dictionary page `dict`,
    /// and returns which; `None` if the batch must end first.
    fn enter_dict(&mut self, dict: &Arc<DictPage>) -> Result<Option<Kind>> {
        if let (Some(kind @ (Kind::Keys | Kind::Indices)), Some((d, _))) = (self.kind, &self.dict)
            && Arc::ptr_eq(d, dict)
        {
            return Ok(Some(kind));
        }
        if !self.leave()? {
            return Ok(None);
        }
        // The inner family holds no slot: the batch had none of its values,
        // or `leave` took them
        let values = self.dict_values(dict)?;
        let kind = match values.lossy.is_none() && dict.len as u64 <= self.keys.entries() {
            true => Kind::Keys,
            false => Kind::Indices,
        };
        self.dict = Some((Arc::clone(dict), Arc::clone(&values.array)));
        self.begin(kind)?;
        Ok(Some(kind))
    }

    /// Makes the next slots values of the inner family; `false` if the batch
    /// must end first.
    fn enter_values(&mut self) -> Result<bool> {
        if self.kind == Some(Kind::Values) {
            return Ok(true);
        }
        if !self.leave()? {
            return Ok(false);
        }
        self.dict = None;
        self.begin(Kind::Values)?;
        Ok(true)
    }

    /// Makes `kind` that of the next slots, after the null slots of none.
    fn begin(&mut self, kind: Kind) -> Result<()> {
        self.kind = Some(kind);
        let nulls = std::mem::take(&mut self.nulls);
        let room = self.reserve.max(nulls);
        match kind {
            Kind::Keys => {
                self.keys.reserve(room)?;
                self.keys.nulls(nulls)
            }
            Kind::Indices => {
                super::reserve(&mut self.indices, room)?;
                self.indices.resize(self.indices.len() + nulls, 0);
                Ok(())
            }
            Kind::Values => {
                self.inner.reserve(room)?;
                match nulls {
                    0 => Ok(()),
                    n => self.inner.nulls(n),
                }
            }
        }
    }

    /// Ends the segment of the slots of the current kind: interns their
    /// values into the batch's dictionary (see [`Segments`]).
    fn close_segment(&mut self) -> Result<()> {
        let Some(kind) = self.kind else {
            return Ok(());
        };
        let n = self.len - self.start;
        if !self.segments.open {
            self.segments.open = true;
            self.interner.clear();
        }
        super::reserve(&mut self.segments.ids, n)?;
        match kind {
            Kind::Values => {
                // Sized for the batch, not the segment: copied if kept
                let values = self.inner.finish_ir(n, None)?.into_shared();
                let mut ids = std::mem::take(&mut self.segments.ids);
                let added = self.segments.add(
                    &mut self.interner,
                    values,
                    false,
                    &mut ids,
                    &self.value_type,
                );
                self.segments.ids = ids;
                added?;
            }
            Kind::Keys | Kind::Indices => self.close_keys(kind, n)?,
        }
        self.kind = None;
        self.start = self.len;
        self.dict = None;
        Ok(())
    }

    /// [`Self::close_segment`] of `n` keys or indices of the dictionary of
    /// the batch: each entry they select is interned once, and the slots
    /// take its id.
    fn close_keys(&mut self, kind: Kind, n: usize) -> Result<()> {
        let values = match &self.dict {
            Some((_, values)) => Arc::clone(values),
            None => Arc::new(IrColumn::new_empty(&self.value_type)?),
        };
        let local = self.interner.local.get_or_insert_with(FixedDictionary::new);
        local.clear();
        let mut ids = Vec::new();
        super::reserve(&mut ids, n)?;
        let range = values
            .len()
            .checked_sub(1)
            .map(|last| (0, u32::try_from(last).unwrap_or(u32::MAX)));
        match kind {
            Kind::Keys => self.keys.intern(local, range, &mut ids)?,
            _ => local.intern(&self.indices, range, &mut ids)?,
        }
        self.keys.clear();
        self.indices.clear();
        if ids.len() != n {
            return Err(lost_slots(&self.what, ids.len(), n));
        }
        let segment_ids = &mut self.segments.ids;
        if values.is_empty() {
            // The slots of an empty dictionary are null: they hold no value
            segment_ids.resize(segment_ids.len() + n, 0);
            return Ok(());
        }
        // The entries the slots select, each once, in the order they first
        // occur
        let mut entries = Vec::new();
        super::reserve(&mut entries, local.len())?;
        entries.extend((0..local.len()).map(|k| local.value(k as u32) as usize));
        let used = take(&values, &entries, &self.value_type)?;
        let mut entry_ids = Vec::new();
        super::reserve(&mut entry_ids, entries.len())?;
        self.segments.add(
            &mut self.interner,
            used,
            true,
            &mut entry_ids,
            &self.value_type,
        )?;
        let segment_ids = &mut self.segments.ids;
        for &id in &ids {
            let id = entry_ids.get(id as usize).copied();
            segment_ids.push(id.ok_or_else(|| lost_slots(&self.what, 0, n))?);
        }
        Ok(())
    }

    /// Appends `n` slots with a value to the record of [`Self::slots`].
    fn valid_slots(&mut self, n: usize) {
        if let Some(b) = &mut self.slots {
            b.append_n(n, true);
        }
    }

    /// The record of [`Self::slots`], made at the first null slot of a leaf.
    fn null_record(&mut self) -> Option<&mut BitBufferBuilder> {
        if self.short_reads {
            return None;
        }
        let len = self.len;
        Some(self.slots.get_or_insert_with(|| {
            let mut b = BitBufferBuilder::new(len.max(64));
            b.append_n(len, true);
            b
        }))
    }

    /// Appends the first `len` slots of `bits`, of which `valid` are set, to
    /// the record of [`Self::slots`].
    fn slot_bits(&mut self, bits: &[u8], len: usize, valid: usize) {
        if valid == len {
            return self.valid_slots(len);
        }
        if let Some(b) = self.null_record() {
            b.append_packed_range(0..len, bits);
        }
    }

    /// Sets the keys of the batch from `ids` (see [`renumber`]); the ids
    /// of the values they select, in key order.
    fn keys_of(
        &mut self,
        ids: Vec<u32>,
        distinct: usize,
        held: Option<Mask<'_>>,
    ) -> Result<Vec<u32>> {
        let (keys, olds) = renumber(ids, distinct, held, &self.what)?;
        if olds.len() as u64 > self.keys.entries() {
            return Err(ParquetError::General(format!(
                "{}: {} distinct values in a batch overflow the keys; read with a wider key \
                 type or a smaller batch size",
                self.what,
                olds.len()
            )));
        }
        self.keys.set(&keys)?;
        Ok(olds)
    }

    /// The dictionary array of the batch of `len` slots: see
    /// [`ValueDecoder::finish`].
    fn finish_batch(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        debug_assert_eq!(len, self.len);
        // The slots that hold a value: the valid ones, and of a required
        // leaf those not under a null struct
        let record = self.slots.take();
        let held = if let Some(nulls) = &nulls {
            Some(nulls.mask())
        } else {
            record
                .as_ref()
                .map(|r| Mask::new(r.as_slice(), 0, r.len()))
                .transpose()?
        };
        let values = if !self.segments.open {
            match self.kind {
                None => {
                    self.keys.nulls(len)?;
                    Arc::new(IrColumn::new_empty(&self.value_type)?)
                }
                Some(Kind::Keys) => match &self.dict {
                    Some((_, values)) => Arc::clone(values),
                    None => Arc::new(IrColumn::new_empty(&self.value_type)?),
                },
                Some(Kind::Indices) => {
                    let indices = std::mem::take(&mut self.indices);
                    let (ids, distinct) = self.interner.indices(&indices, self.dict_len())?;
                    let olds = self.keys_of(ids, distinct, held)?;
                    let mut entries = Vec::new();
                    super::reserve(&mut entries, olds.len())?;
                    entries.extend(olds.iter().map(|&o| self.interner.index(o)));
                    self.indices = indices;
                    self.indices.clear();
                    match &self.dict {
                        Some((_, values)) => {
                            Arc::new(take(values, &entries, &self.value_type)?.into_shared())
                        }
                        None => Arc::new(IrColumn::new_empty(&self.value_type)?),
                    }
                }
                Some(Kind::Values) => {
                    let values = self.inner.finish_ir(len, None)?.into_shared();
                    Arc::new(self.pack(&values, held)?.into_shared())
                }
            }
        } else {
            self.close_segment()?;
            // Null slots while the batch had no kind, which only its first
            // slots can be
            let nulls = std::mem::take(&mut self.nulls);
            super::reserve(&mut self.segments.ids, nulls)?;
            let ids = &mut self.segments.ids;
            ids.resize(ids.len() + nulls, 0);
            let Segments {
                ids,
                values,
                distinct,
                ..
            } = std::mem::take(&mut self.segments);
            if ids.len() != len {
                return Err(lost_slots(&self.what, ids.len(), len));
            }
            let olds = self.keys_of(ids, distinct, held)?;
            Arc::new(gather(values, &olds, distinct, &self.value_type)?.into_shared())
        };
        self.kind = None;
        self.dict = None;
        self.len = 0;
        self.start = 0;
        self.nulls = 0;

        if self.value_type == IrType::Null {
            // Every slot of a dictionary of nulls is null.
            self.keys.clear();
            self.keys.nulls(len)?;
            let mut bits = BitBufferBuilder::try_with_capacity(len)?;
            bits.try_append_n(len, false)?;
            let none = Some(IrNulls::from_valid_bits(bits.finish_bitmap()));
            return self
                .keys
                .finish(len, none, Arc::new(IrColumn::new_empty(&IrType::Null)?));
        }
        // The slots without a validity that hold no value (a required leaf
        // under a null struct, and the padding the assembly of a field adds
        // to a batch of none) hold key 0, which must select a value: the
        // inner family's default when the batch has no value of its own
        let values = if len > 0 && nulls.is_none() && values.is_empty() {
            self.inner.nulls(1)?;
            Arc::new(self.inner.finish_ir(1, None)?.into_shared())
        } else {
            values
        };
        self.keys.finish(len, nulls, values)
    }

    /// The values of the dictionary of the batch.
    fn dict_len(&self) -> usize {
        self.dict.as_ref().map_or(0, |(d, _)| d.len)
    }

    /// The keys of `values`, one per slot, and the dictionary of the
    /// distinct values of the slots `held` says hold one.
    fn pack(&mut self, values: &IrColumn, held: Option<Mask<'_>>) -> Result<IrColumn> {
        self.interner.clear();
        let mut ids = Vec::new();
        let distinct = self.interner.values(values, &mut ids)?;
        // The slot where each id first occurs: ids are numbered in the
        // order they first occur
        let mut firsts = Vec::new();
        super::reserve(&mut firsts, distinct)?;
        for (slot, &id) in ids.iter().enumerate() {
            if id as usize == firsts.len() {
                firsts.push(slot);
            }
        }
        if firsts.len() != distinct {
            return Err(lost_slots(&self.what, firsts.len(), distinct));
        }
        let olds = self.keys_of(ids, distinct, held)?;
        let mut positions = Vec::new();
        super::reserve(&mut positions, olds.len())?;
        for &o in &olds {
            let slot = firsts.get(o as usize).copied();
            positions.push(slot.ok_or_else(|| lost_slots(&self.what, olds.len(), distinct))?);
        }
        take(values, &positions, &self.value_type)
    }
}

/// The dictionary of a batch of a leaf while its slots change kind, built
/// as each segment of slots of one kind ends ([`DictFamily::close_segment`]):
/// an id per slot, of the values the batch's interner gives ids in the
/// order it first sees them.
///
/// A segment of keys or indices adds the entries of its dictionary that its
/// slots select, each once (and copies them once, to intern them); a
/// segment of values adds its values, and keeps those the dictionary did not
/// hold yet. What a segment of `n` slots holds past its end is then `n` ids
/// and, at most, the entries of the dictionary or the values of the slots
/// it adds; while it ends, the indices (or keys) and ids of its slots, and
/// a copy of the entries they select.
#[derive(Default)]
struct Segments {
    /// Whether a segment ended in the batch, and the interner holds its
    /// values.
    open: bool,
    /// The id of each slot of the segments ended.
    ids: Vec<u32>,
    /// The distinct values, in id order: those of these arrays one after
    /// the other.
    values: Vec<IrColumn>,
    /// The distinct values.
    distinct: usize,
}

impl Segments {
    /// Interns `values`, appending an id per value to `ids`, and keeps
    /// those that are new: in `values` itself if they all are and it is
    /// `exact` (its buffers no larger than its values), else copied.
    fn add(
        &mut self,
        interner: &mut Interner,
        values: IrColumn,
        exact: bool,
        ids: &mut Vec<u32>,
        data_type: &IrType,
    ) -> Result<()> {
        let start = ids.len();
        let before = self.distinct;
        self.distinct = interner.values(&values, ids)?;
        // The new ids are numbered from `before` in the order they first
        // occur
        let mut rows = Vec::new();
        super::reserve(&mut rows, self.distinct - before)?;
        let mut next = before;
        for (row, &id) in ids.get(start..).unwrap_or_default().iter().enumerate() {
            if id as usize == next {
                rows.push(row);
                next += 1;
            }
        }
        if next != self.distinct {
            return Err(ParquetError::General(format!(
                "{} values of {} interned in a batch's dictionary",
                next - before,
                self.distinct - before
            )));
        }
        match rows.len() {
            0 => {}
            n if exact && n == values.len() => self.values.push(values),
            _ => self.values.push(take(&values, &rows, data_type)?),
        }
        Ok(())
    }
}

/// The values of ids `olds`, of the `distinct` values of the arrays
/// `values` one after the other, in that order.
fn gather(
    mut values: Vec<IrColumn>,
    olds: &[u32],
    distinct: usize,
    data_type: &IrType,
) -> Result<IrColumn> {
    let identity = olds.len() == distinct && olds.iter().enumerate().all(|(i, &o)| o as usize == i);
    if identity && values.len() == 1 {
        return Ok(values.pop().expect("one array of values"));
    }
    // The first id of each array
    let mut starts = Vec::new();
    super::reserve(&mut starts, values.len())?;
    let mut at = 0usize;
    for v in &values {
        starts.push(at);
        at = at.saturating_add(v.len());
    }
    let mut picks = Vec::new();
    super::reserve(&mut picks, olds.len())?;
    for &o in olds {
        let o = o as usize;
        let i = starts.partition_point(|&s| s <= o).saturating_sub(1);
        match (starts.get(i), values.get(i)) {
            (Some(&s), Some(v)) if o - s < v.len() => picks.push((i, o - s)),
            _ => {
                return Err(ParquetError::General(format!(
                    "id {o} past the {at} values of a batch's dictionary"
                )));
            }
        }
    }
    take_from(&values, &picks, data_type)
}

/// The error of a batch of the column `what` whose slots and ids disagree,
/// which the code prevents.
fn lost_slots(what: &str, ids: usize, slots: usize) -> ParquetError {
    ParquetError::General(format!(
        "{what}: {ids} ids of a batch's dictionary for {slots} slots"
    ))
}

/// The batch's keys of `ids`, the ids of the values of its slots (of
/// `distinct` ids, numbered in the order they first occur), and the ids
/// they select in key order: with the validity `nulls`, the ids of the
/// valid slots renumbered in the order they first occur at a valid slot,
/// and 0 at a null slot. Ids are renumbered in place.
fn renumber(
    mut ids: Vec<u32>,
    distinct: usize,
    nulls: Option<Mask<'_>>,
    what: &str,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let past = |id: u32| {
        ParquetError::General(format!(
            "{what}: id {id} past the {distinct} values of a batch's dictionary"
        ))
    };
    let mut olds = Vec::new();
    match nulls.filter(|n| n.null_count() > 0) {
        None => {
            if let Some(&id) = ids.iter().max()
                && id as usize >= distinct
            {
                return Err(past(id));
            }
            super::reserve(&mut olds, distinct)?;
            olds.extend(0..distinct as u32);
        }
        Some(nulls) => {
            if nulls.len() != ids.len() {
                return Err(lost_slots(what, ids.len(), nulls.len()));
            }
            let mut new = Vec::new();
            super::reserve(&mut new, distinct)?;
            new.resize(distinct, u32::MAX);
            let mut at = 0;
            for (start, end) in nulls.valid_runs() {
                ids.get_mut(at..start).unwrap_or_default().fill(0);
                for id in ids.get_mut(start..end).unwrap_or_default() {
                    let n = new.get_mut(*id as usize).ok_or_else(|| past(*id))?;
                    if *n == u32::MAX {
                        *n = olds.len() as u32;
                        super::reserve(&mut olds, 1)?;
                        olds.push(*id);
                    }
                    *id = *n;
                }
                at = end;
            }
            ids.get_mut(at..).unwrap_or_default().fill(0);
        }
    }
    Ok((ids, olds))
}

#[cfg(test)]
thread_local! {
    static MOST_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The most bytes of one array of values that the dictionary families of
/// this thread built since the last call, which resets it; for tests.
#[cfg(test)]
pub(crate) fn most_built() -> usize {
    MOST_BUILT.replace(0)
}

/// Records `array` for [`most_built`].
fn built(array: IrColumn) -> IrColumn {
    #[cfg(test)]
    MOST_BUILT.with(|m| m.set(m.get().max(test_buffer_size(array.data()))));
    array
}

#[cfg(test)]
fn test_buffer_size(data: &C) -> usize {
    fn bytes<T>(v: &Storage<T>) -> usize {
        match v {
            Storage::Owned(v) => v.capacity() * size_of::<T>(),
            Storage::Shared(v) => v.len(),
        }
    }
    match data {
        C::Binary { offsets, values } => {
            bytes(values)
                + match offsets {
                    Offsets::I32(v) => bytes(v),
                    Offsets::I64(v) => bytes(v),
                }
        }
        C::View { views, buffers } => bytes(views) + buffers.iter().map(bytes).sum::<usize>(),
        C::FixedSizeBinary { values, .. } => bytes(values),
        _ => 0,
    }
}

/// The values of `array` at `positions`, in that order.
fn take(array: &IrColumn, positions: &[usize], data_type: &IrType) -> Result<IrColumn> {
    let mut picks = Vec::new();
    super::reserve(&mut picks, positions.len())?;
    picks.extend(positions.iter().map(|&p| (0, p)));
    take_from(std::slice::from_ref(array), &picks, data_type)
}

/// The values of `arrays` (of `data_type`) at `picks`, each an array and
/// a position in it, in that order. The buffers of the result are
/// allocated, fallibly, at their final sizes before they are filled.
fn take_from(
    arrays: &[IrColumn],
    picks: &[(usize, usize)],
    data_type: &IrType,
) -> Result<IrColumn> {
    let mut spans: Vec<Span<'_>> = Vec::new();
    for &(a, row) in picks {
        let source = arrays
            .get(a)
            .ok_or_else(|| ParquetError::General("missing dictionary source".into()))?;
        if let Some(last) = spans.last_mut()
            && let Some((previous, start)) = last.source
            && std::ptr::eq(previous, source)
            && start + last.len == row
        {
            last.len += 1;
        } else {
            super::reserve(&mut spans, 1)?;
            spans.push(Span {
                source: Some((source, row)),
                len: 1,
            });
        }
    }
    Ok(built(gather_spans(data_type, false, &spans)?))
}

/// The interners of the dictionaries that batches of values build, kept
/// from batch to batch.
#[derive(Default)]
struct Interner {
    w4: Option<FixedDictionary<u32>>,
    w8: Option<FixedDictionary<u64>>,
    w16: Option<FixedDictionary<u128>>,
    bytes: Option<ByteDictionary>,
    /// The ids of `false` and `true`, once seen.
    bools: [Option<u32>; 2],
    /// The distinct values of the types without an interner: booleans and
    /// nulls.
    count: usize,
    /// The interner of the indices of a dictionary page, apart from those
    /// of values.
    local: Option<FixedDictionary<u32>>,
}

/// The values of `width` bytes of `data`, a buffer of an array of `len`
/// values from value `offset`.
fn fixed_bytes(data: &[u8], offset: usize, len: usize, width: usize) -> Result<&[u8]> {
    offset
        .checked_mul(width)
        .zip(offset.checked_add(len).and_then(|e| e.checked_mul(width)))
        .and_then(|(s, e)| data.get(s..e))
        .ok_or_else(|| ParquetError::General("an array shorter than its length".to_string()))
}

/// The values interned at a time from a temporary block.
const BLOCK: usize = 1024;

impl Interner {
    /// Forgets the values interned, keeping the allocations.
    fn clear(&mut self) {
        if let Some(d) = &mut self.w4 {
            d.clear();
        }
        if let Some(d) = &mut self.w8 {
            d.clear();
        }
        if let Some(d) = &mut self.w16 {
            d.clear();
        }
        if let Some(d) = &mut self.bytes {
            d.clear_sparse();
        }
        self.bools = [None; 2];
        self.count = 0;
    }

    /// An id per index of `indices`, of a dictionary of `len` values, in the
    /// order they first occur, and the number of ids; see [`Self::index`].
    fn indices(&mut self, indices: &[u32], len: usize) -> Result<(Vec<u32>, usize)> {
        let d = self.local.get_or_insert_with(FixedDictionary::new);
        d.clear();
        let mut ids = Vec::new();
        super::reserve(&mut ids, indices.len())?;
        let range = (len > 0).then(|| (0u32, (len - 1) as u32));
        d.intern(indices, range, &mut ids)?;
        Ok((ids, d.len()))
    }

    /// The index of id `id` of the last [`Self::indices`], below the
    /// number of ids it returned.
    fn index(&self, id: u32) -> usize {
        self.local.as_ref().map_or(0, |d| d.value(id) as usize)
    }

    /// Interns the values of the array `data`, valid or not, appending an
    /// id per slot to `ids`: equal for equal values, numbered in the order
    /// they first occur since [`Self::clear`]. Returns the number of ids.
    fn values(&mut self, column: &IrColumn, ids: &mut Vec<u32>) -> Result<usize> {
        let (len, offset) = (column.len(), column.offset());
        debug_assert!(matches!(column.data(), C::Null) || null_count(column) == 0);
        let end = offset + len;
        super::reserve(ids, len)?;
        fn scalar_slice<T: Scalar>(buffer: &Storage<T>) -> Result<(&[u8], usize)> {
            Ok((values_scalar_bytes(buffer)?, size_of::<T>()))
        }
        let (raw, width) = match column.data() {
            C::Null => {
                ids.resize(ids.len() + len, 0);
                self.count = self.count.max(usize::from(len > 0));
                return Ok(self.count);
            }
            C::Boolean(bits) => {
                for i in offset..end {
                    let b = par1_ir::bit::get_bit(bits.bytes(), i);
                    let id = match &mut self.bools[usize::from(b)] {
                        Some(id) => *id,
                        slot @ None => {
                            let id = self.count as u32;
                            self.count += 1;
                            *slot.insert(id)
                        }
                    };
                    ids.push(id);
                }
                return Ok(self.count);
            }
            C::Binary { offsets, values } => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                match offsets {
                    Offsets::I32(v) => {
                        d.intern_offsets(&v.as_slice()?[offset..=end], values.bytes(), ids)?
                    }
                    Offsets::I64(v) => {
                        d.intern_offsets(&v.as_slice()?[offset..=end], values.bytes(), ids)?
                    }
                }
                return Ok(d.len());
            }
            C::View { views, buffers } => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_views(&views.as_slice()?[offset..end], buffers, ids)?;
                return Ok(d.len());
            }
            C::FixedSizeBinary { width, values } if *width != 0 => {
                return self.fixed(
                    fixed_bytes(values.bytes(), offset, len, *width)?,
                    *width,
                    ids,
                );
            }
            C::Int8(v) => scalar_slice(v)?,
            C::UInt8(v) => scalar_slice(v)?,
            C::Int16(v) => scalar_slice(v)?,
            C::UInt16(v) | C::Float16(v) => scalar_slice(v)?,
            C::Int32(v) | C::YearMonth(v) => scalar_slice(v)?,
            C::UInt32(v) => scalar_slice(v)?,
            C::Float32(v) => scalar_slice(v)?,
            C::Int64(v) => scalar_slice(v)?,
            C::UInt64(v) => scalar_slice(v)?,
            C::Float64(v) => scalar_slice(v)?,
            C::DayTime(v) => scalar_slice(v)?,
            C::MonthDayNano(v) => scalar_slice(v)?,
            C::Decimal128(v) => scalar_slice(v)?,
            C::Decimal256(v) => scalar_slice(v)?,
            _ => {
                return Err(ParquetError::General(
                    "cannot intern this column layout".into(),
                ));
            }
        };
        self.fixed(&raw[offset * width..end * width], width, ids)
    }

    /// Interns the values of `width` bytes of `bytes` to `ids`, a block at
    /// a time; the number of distinct values.
    fn fixed(&mut self, bytes: &[u8], width: usize, ids: &mut Vec<u32>) -> Result<usize> {
        let blocks = bytes.chunks(BLOCK.saturating_mul(width));
        match width {
            1 | 2 | 4 => {
                let d = self.w4.get_or_insert_with(FixedDictionary::new);
                let mut block = [0u32; BLOCK];
                for chunk in blocks {
                    let mut n = 0;
                    for (v, b) in block.iter_mut().zip(chunk.chunks_exact(width)) {
                        let mut w = [0u8; 4];
                        w[..b.len()].copy_from_slice(b);
                        *v = u32::from_le_bytes(w);
                        n += 1;
                    }
                    d.intern(&block[..n], None, ids)?;
                }
                Ok(d.len())
            }
            8 => {
                let d = self.w8.get_or_insert_with(FixedDictionary::new);
                let mut block = [0u64; BLOCK];
                for chunk in blocks {
                    let values = chunk.as_chunks::<8>().0;
                    for (v, &b) in block.iter_mut().zip(values) {
                        *v = u64::from_le_bytes(b);
                    }
                    d.intern(&block[..values.len()], None, ids)?;
                }
                Ok(d.len())
            }
            16 => {
                let d = self.w16.get_or_insert_with(FixedDictionary::new);
                let mut block = vec![0u128; BLOCK];
                for chunk in blocks {
                    let values = chunk.as_chunks::<16>().0;
                    for (v, &b) in block.iter_mut().zip(values) {
                        *v = u128::from_le_bytes(b);
                    }
                    d.intern(&block[..values.len()], None, ids)?;
                }
                Ok(d.len())
            }
            w => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                let mut offsets = vec![0i64; BLOCK + 1];
                for chunk in blocks {
                    let n = chunk.len() / w;
                    for (i, o) in offsets.iter_mut().enumerate().take(n + 1) {
                        *o = (i * w) as i64;
                    }
                    d.intern_offsets(&offsets[..=n], chunk, ids)?;
                }
                Ok(d.len())
            }
        }
    }
}

impl DynValueDecoder for DictFamily {
    fn open_values(
        &self,
        encoding: EncodingCode,
        section: &'static [u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues> {
        match known(encoding)? {
            e @ (Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY) => {
                let ctx = DictCtl::new(dictionary, pages);
                let ix = indices(e, section, ctx, |body, len| {
                    Ok(DictPage {
                        body: body.clone(),
                        len,
                        values: OnceLock::new(),
                    })
                })
                .expect("matched dictionary encoding")?;
                Ok(Box::new(DictPageValues::Keys(ix)))
            }
            _ => {
                let mut none = Dictionary::new();
                let inner = self
                    .inner
                    .open_values(encoding, section, &mut none, pages)?;
                Ok(Box::new(DictPageValues::Inner(inner)))
            }
        }
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.reserve = rows;
        match self.kind {
            None => Ok(()),
            Some(Kind::Keys) => self.keys.reserve(rows),
            Some(Kind::Indices) => super::reserve(&mut self.indices, rows),
            Some(Kind::Values) => self.inner.reserve(rows),
        }
    }

    fn dense(&mut self, values: &mut dyn Any, page: &PageCtl<'_>, n: usize) -> Result<usize> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let taken = match values {
            DictPageValues::Keys(ix) => {
                let dict = Arc::clone(&ix.dict);
                match self.enter_dict(&dict)? {
                    None => 0,
                    Some(Kind::Keys) => {
                        self.keys.decode(ix, n)?;
                        n
                    }
                    Some(_) => {
                        let start = self.indices.len();
                        ix.indices
                            .decode_checked(n, dict.len as u32, &mut self.indices)?;
                        dict.check(&self.indices[start..])?;
                        n
                    }
                }
            }
            DictPageValues::Inner(v) => match self.enter_values()? {
                true => self.inner.dense(v.as_mut(), page, n)?,
                false => 0,
            },
        };
        self.valid_slots(taken);
        self.len += taken;
        Ok(taken)
    }

    fn spaced(
        &mut self,
        values: &mut dyn Any,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let taken = match values {
            DictPageValues::Keys(ix) => {
                let dict = Arc::clone(&ix.dict);
                let validity = slots.validity(slots.len)?;
                match self.enter_dict(&dict)? {
                    None => 0,
                    Some(Kind::Keys) => {
                        self.keys.decode_spaced(ix, &validity)?;
                        slots.len
                    }
                    Some(_) => {
                        let start = self.indices.len();
                        let bound = dict.len as u32;
                        ix.indices.decode_checked(
                            validity.valid_count(),
                            bound,
                            &mut self.indices,
                        )?;
                        dict.check(&self.indices[start..])?;
                        spread_in_place(&mut self.indices, start, &validity)?;
                        slots.len
                    }
                }
            }
            DictPageValues::Inner(v) => match self.enter_values()? {
                true => self.inner.spaced(v.as_mut(), page, slots)?,
                false => 0,
            },
        };
        let valid = match taken == slots.len {
            true => slots.valid,
            false => UnalignedBitChunk::new(slots.bits, 0, taken).count_ones(),
        };
        self.slot_bits(slots.bits, taken, valid);
        self.len += taken;
        Ok(taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        match self.kind {
            None => self.nulls += n,
            Some(Kind::Keys) => self.keys.nulls(n)?,
            Some(Kind::Indices) => {
                super::reserve(&mut self.indices, n)?;
                self.indices.resize(self.indices.len() + n, 0);
            }
            Some(Kind::Values) => self.inner.nulls(n)?,
        }
        if let Some(b) = self.null_record() {
            b.append_n(n, false);
        }
        self.len += n;
        Ok(())
    }

    fn skip(&mut self, values: &mut dyn Any, n: usize) -> Result<()> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(ix) => ix.indices.skip(n),
            DictPageValues::Inner(v) => self.inner.skip(v.as_mut(), n),
        }
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        self.finish_batch(len, nulls)
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        self.inner.dictionary_column(body, n)
    }

    fn dictionary_indices_mut<'b>(
        &self,
        values: &'b mut dyn Any,
    ) -> Option<&'b mut HybridDecoder<'static>> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(ix) => Some(&mut ix.indices),
            DictPageValues::Inner(_) => None,
        }
    }

    fn plain_mut<'b>(&self, values: &'b mut dyn Any) -> Option<(&'b [u8], &'b mut usize)> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(_) => None,
            DictPageValues::Inner(v) => self.inner.plain_mut(v.as_mut()),
        }
    }

    fn supports_dict_select(&self) -> bool {
        false
    }

    fn eval_select_dict_page(
        &mut self,
        _values: &mut dyn Any,
        _ctl: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn select_page(
        &mut self,
        values: &mut dyn Any,
        ctl: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        debug_assert!(self.short_reads, "select_page is flat-leaf only");
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let batch_before = ctl.batch.len();
        let outcome =
            match values {
                DictPageValues::Keys(ix) => {
                    let dict = Arc::clone(&ix.dict);
                    match self.enter_dict(&dict)? {
                        None => MaskedStep::Done(0),
                        Some(Kind::Keys) => {
                            let consumed_rows =
                                select_dict_indices_all(ctl, &mut ix.indices, dict.len, |key| {
                                    match key {
                                        None => self.keys.push_null(),
                                        Some(k) => self.keys.push_index(k),
                                    }
                                })?;
                            MaskedStep::Done(consumed_rows)
                        }
                        Some(Kind::Indices) => {
                            let consumed_rows =
                                select_dict_indices_all(ctl, &mut ix.indices, dict.len, |key| {
                                    match key {
                                        None => {
                                            super::reserve(&mut self.indices, 1)?;
                                            self.indices.push(0);
                                        }
                                        Some(k) => {
                                            dict.check(&[k])?;
                                            super::reserve(&mut self.indices, 1)?;
                                            self.indices.push(k);
                                        }
                                    }
                                    Ok(())
                                })?;
                            MaskedStep::Done(consumed_rows)
                        }
                        Some(Kind::Values) => unreachable!("enter_dict never returns Values"),
                    }
                }
                DictPageValues::Inner(v) => {
                    if !self.enter_values()? {
                        MaskedStep::Done(0)
                    } else {
                        self.inner.select_page(v.as_mut(), ctl)?
                    }
                }
            };
        if let MaskedStep::Done(_) = outcome {
            self.len += ctl.batch.len() - batch_before;
        }
        Ok(outcome)
    }

    fn decode_masked(
        &mut self,
        _values: &mut dyn Any,
        _mask: &ValueMask<'_>,
        _ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        Ok(MaskedStep::Fallback)
    }

    fn finish_selected_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        self.finish_ir(len, nulls)
    }

    fn supports_sparse_dict(&self) -> bool {
        false
    }

    fn resolve_sparse_dict(
        &mut self,
        _pages: &mut Pages,
        _dict_header: &crate::page::DictionaryHeader,
        _keys: &[u32],
        _slots: usize,
        _slots_validity: Option<&[u8]>,
        _cursor_out: Option<&mut Option<super::SparseDictCursor>>,
    ) -> Result<()> {
        unreachable!("resolve_sparse_dict called when supports_sparse_dict is false")
    }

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

    fn as_views(&mut self) -> Option<&mut super::bytes::Views> {
        None
    }
}
