//! Columns read as dictionary-encoded IR columns: the family [`DictFamily`],
//! which wraps the family of the dictionary's value type.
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

use std::sync::{Arc, OnceLock};

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::buffer::RawBuf;
use par1_ir::column::{DictKeys, SharedDict};
use par1_ir::schema::{DictKey, IrType};
use par1_ir::{BitSlice, IrColumn, IrData, Validity};
use par1_kernel::dict::keys::{Key, decode_keys};
use par1_kernel::dict::{ByteDictionary, FixedDictionary};
use par1_kernel::levels::BoundLevel;
use par1_kernel::rle::{BoundHybrid, HybridState};
use par1_kernel::spread::spread_in_place;

use crate::page::{PageBuffer, Pages};
use crate::selection::{MaskSlice, SelectionView};
use crate::transform::gather::{Span, gather as gather_spans};
use crate::transform::{compact_column_view, compact_validity_view};

use super::dict_scan::{DictMatchCtl, match_dict_extent};
use super::extent::PageExtent;
use super::{
    DictCtl, DictEmit, Dictionary, DynValueDecoder, ErasedValues, IndicesState, LazyValidity,
    Lossy, MaskedStep, PageCtl, SelectCtl, Slots, check_nulls_len, finish_masked_slots, indices,
    known, rest, select_dict_values, select_page_via_decode_masked_with,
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
    array: SharedDict,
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
/// lifetime-free indices cursor of a dictionary-encoded page, or the inner
/// decoder's erased page values.
enum DictPageValues {
    Keys(IndicesState<DictPage>),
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
/// and tagged with whether the logical dictionary key type is signed.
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
    /// Creates an empty key buffer matching `key`.
    pub(crate) fn from_dict_key(key: DictKey) -> Self {
        let (signed, buf) = match key {
            DictKey::I8 => (true, UnsignedKeys::U8(Vec::new())),
            DictKey::I16 => (true, UnsignedKeys::U16(Vec::new())),
            DictKey::I32 => (true, UnsignedKeys::U32(Vec::new())),
            DictKey::I64 => (true, UnsignedKeys::U64(Vec::new())),
            DictKey::U8 => (false, UnsignedKeys::U8(Vec::new())),
            DictKey::U16 => (false, UnsignedKeys::U16(Vec::new())),
            DictKey::U32 => (false, UnsignedKeys::U32(Vec::new())),
            DictKey::U64 => (false, UnsignedKeys::U64(Vec::new())),
        };
        Self { signed, buf }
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

    fn len(&self) -> usize {
        with_keys_ref!(self, v => v.len())
    }

    fn clear(&mut self) {
        with_keys!(self, v: _K => v.clear());
    }

    #[inline(never)]
    fn reserve(&mut self, n: usize) -> Result<()> {
        with_keys!(self, v: _K => super::reserve(v, n))
    }

    /// Appends the next `n` indices of `indices` as keys of a dictionary of
    /// `dict_len` values.
    #[inline(never)]
    fn decode(&mut self, indices: &mut BoundHybrid<'_>, dict_len: usize, n: usize) -> Result<()> {
        debug_assert!(dict_len as u64 <= self.entries());
        with_keys!(self, v: _K => decode_keys(indices, dict_len, n, v))
    }

    /// Appends one key per slot of `validity`: the next index of `indices`
    /// at a valid slot, 0 at a null one.
    #[inline(never)]
    fn decode_spaced(
        &mut self,
        indices: &mut BoundHybrid<'_>,
        dict_len: usize,
        validity: &BitSlice<'_>,
    ) -> Result<()> {
        debug_assert!(dict_len as u64 <= self.entries());
        with_keys!(self, v: _K => {
            let start = v.len();
            decode_keys(indices, dict_len, validity.valid_count(), v)?;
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

    /// Spreads dense keys appended since `start` across `slots`.
    #[inline(never)]
    fn spread(&mut self, start: usize, slots: &Slots<'_>) -> Result<usize> {
        let validity = slots.validity(slots.len())?;
        with_keys!(self, v: _K => spread_in_place(v, start, &validity))?;
        Ok(slots.len())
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

    /// Compacts buffered keys in place to the rows selected by `mask`.
    #[inline(never)]
    fn compact(&mut self, mask: MaskSlice<'_>) {
        with_keys!(self, v: _K => {
            debug_assert_eq!(v.len(), mask.len());
            let mut write = 0usize;
            for run in mask.iter_runs() {
                let n = run.end - run.start;
                if write != run.start {
                    v.copy_within(run, write);
                }
                write += n;
            }
            v.truncate(write);
        });
    }

    /// Moves checked keys into a dictionary column, clearing the key buffer.
    #[inline(never)]
    fn finish(
        &mut self,
        len: usize,
        nulls: Option<Validity>,
        values: SharedDict,
    ) -> Result<IrColumn> {
        let (key_type, raw) = match (self.signed, &mut self.buf) {
            (true, UnsignedKeys::U8(v)) => (DictKey::I8, RawBuf::from_vec(std::mem::take(v))),
            (false, UnsignedKeys::U8(v)) => (DictKey::U8, RawBuf::from_vec(std::mem::take(v))),
            (true, UnsignedKeys::U16(v)) => (DictKey::I16, RawBuf::from_vec(std::mem::take(v))),
            (false, UnsignedKeys::U16(v)) => (DictKey::U16, RawBuf::from_vec(std::mem::take(v))),
            (true, UnsignedKeys::U32(v)) => (DictKey::I32, RawBuf::from_vec(std::mem::take(v))),
            (false, UnsignedKeys::U32(v)) => (DictKey::U32, RawBuf::from_vec(std::mem::take(v))),
            (true, UnsignedKeys::U64(v)) => (DictKey::I64, RawBuf::from_vec(std::mem::take(v))),
            (false, UnsignedKeys::U64(v)) => (DictKey::U64, RawBuf::from_vec(std::mem::take(v))),
        };
        let keys = DictKeys::from_raw(key_type, raw)?;
        Ok(IrColumn::try_new_dict(keys, values, 0, len, nulls)?)
    }
}

/// Storage mode for an active dictionary-page segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictKind {
    /// Keys of the dictionary of the batch.
    Keys,
    /// Indices of the dictionary of the batch, which holds more values than
    /// the keys index, or values that a read must not return: the batch's
    /// dictionary is the values its indices select.
    Indices,
}

/// Active trailing segment of slots accumulated since batch start or the last
/// closed segment.
enum ActiveSegment {
    /// Only placeholder null slots have arrived since batch start or the last
    /// closed segment.
    LeadingNulls(usize),
    /// Keys backed directly by `page` and its decoded `values`.
    Keys {
        page: Arc<DictPage>,
        values: SharedDict,
    },
    /// Indirect `u32` indices backed by `page` and its decoded `values`.
    Indices {
        page: Arc<DictPage>,
        values: SharedDict,
    },
    /// Materialized values appended to `DictFamily::inner`.
    Values,
}

/// Policy and state for crossing page-kind or dictionary boundaries within a
/// batch.
enum BatchBoundary {
    /// Flat column: a batch ends where the kind of page changes, and
    /// `select_page` is permitted.
    ShortReads,
    /// Nested leaf: prior segments fold into `segments`, and `slots` records
    /// which slots hold a value (for a required leaf under a null struct, slots
    /// are valid in the array without holding a value).
    MultiSegment {
        segments: Option<Segments>,
        slots: LazyValidity,
    },
}

/// A column read as a dictionary-encoded IR column whose values `inner`
/// decodes: see the [module documentation](self).
pub(crate) struct DictFamily {
    inner: Box<dyn DynValueDecoder>,
    keys: KeyBuf,
    indices: Vec<u32>,
    active: ActiveSegment,
    /// The slots of the batch, and those before its active segment.
    len: usize,
    start: usize,
    boundary: BatchBoundary,
    /// The slots to reserve room for once the active segment kind is known.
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
        let boundary = if short_reads {
            BatchBoundary::ShortReads
        } else {
            BatchBoundary::MultiSegment {
                segments: None,
                slots: LazyValidity::default(),
            }
        };
        Self {
            inner,
            keys,
            indices: Vec::new(),
            active: ActiveSegment::LeadingNulls(0),
            len: 0,
            start: 0,
            boundary,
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
            return Err(ParquetError::general_fmt(format_args!(
                "{}: the {} values of the dictionary page do not fit one array",
                self.what, dict.len
            )));
        };
        let shared = SharedDict::new(array);
        Ok(dict.values.get_or_init(|| DictValues {
            array: shared,
            lossy,
        }))
    }

    /// Ends the slots of the current segment: `false` if the batch must end
    /// there (a flat column), else they become a segment of values.
    fn leave(&mut self) -> Result<bool> {
        if matches!(self.active, ActiveSegment::LeadingNulls(_)) {
            return Ok(true);
        }
        if matches!(self.boundary, BatchBoundary::ShortReads) {
            return Ok(false);
        }
        self.close_segment()?;
        Ok(true)
    }

    /// Makes the next slots keys (or indices) of the dictionary page `dict`,
    /// and returns which; `None` if the batch must end first.
    fn enter_dict(&mut self, dict: &Arc<DictPage>) -> Result<Option<DictKind>> {
        match &self.active {
            ActiveSegment::Keys { page, .. } if Arc::ptr_eq(page, dict) => {
                return Ok(Some(DictKind::Keys));
            }
            ActiveSegment::Indices { page, .. } if Arc::ptr_eq(page, dict) => {
                return Ok(Some(DictKind::Indices));
            }
            _ => {}
        }
        if !self.leave()? {
            return Ok(None);
        }
        // The inner family holds no slot: the batch had none of its values,
        // or `leave` took them.
        let values = self.dict_values(dict)?;
        let (kind, next) = match values.lossy.is_none() && dict.len as u64 <= self.keys.entries() {
            true => (
                DictKind::Keys,
                ActiveSegment::Keys {
                    page: Arc::clone(dict),
                    values: values.array.clone(),
                },
            ),
            false => (
                DictKind::Indices,
                ActiveSegment::Indices {
                    page: Arc::clone(dict),
                    values: values.array.clone(),
                },
            ),
        };
        self.begin(next)?;
        Ok(Some(kind))
    }

    /// Makes the next slots values of the inner family; `false` if the batch
    /// must end first.
    fn enter_values(&mut self) -> Result<bool> {
        if matches!(self.active, ActiveSegment::Values) {
            return Ok(true);
        }
        if !self.leave()? {
            return Ok(false);
        }
        self.begin(ActiveSegment::Values)?;
        Ok(true)
    }

    /// Enters `next`, flushing any leading null placeholder slots into its
    /// backing buffer.
    fn begin(&mut self, next: ActiveSegment) -> Result<()> {
        let nulls = match self.active {
            ActiveSegment::LeadingNulls(n) => n,
            _ => 0,
        };
        let room = self.reserve.max(nulls);
        match &next {
            ActiveSegment::LeadingNulls(_) => {}
            ActiveSegment::Keys { .. } => {
                self.keys.reserve(room)?;
                self.keys.nulls(nulls)?;
            }
            ActiveSegment::Indices { .. } => {
                super::reserve(&mut self.indices, room)?;
                self.indices.resize(self.indices.len() + nulls, 0);
            }
            ActiveSegment::Values => {
                self.inner.reserve(room)?;
                if nulls > 0 {
                    self.inner.nulls(nulls)?;
                }
            }
        }
        self.active = next;
        Ok(())
    }

    /// Ends the active typed segment: interns its values into the batch's
    /// dictionary (see [`Segments`]).
    fn close_segment(&mut self) -> Result<()> {
        if matches!(self.active, ActiveSegment::LeadingNulls(_)) {
            return Ok(());
        }
        let BatchBoundary::MultiSegment { segments, .. } = &mut self.boundary else {
            return Ok(());
        };
        let active = std::mem::replace(&mut self.active, ActiveSegment::LeadingNulls(0));
        let n = self.len - self.start;
        let mut segs = match segments.take() {
            Some(segs) => segs,
            None => {
                self.interner.clear();
                Segments::default()
            }
        };
        let res = (|| -> Result<()> {
            super::reserve(&mut segs.ids, n)?;
            match active {
                ActiveSegment::LeadingNulls(_) => unreachable!(),
                ActiveSegment::Values => {
                    // Sized for the batch, not the segment: copied if kept
                    let values = self.inner.finish_ir(None)?;
                    debug_assert_eq!(values.len(), n);
                    let mut ids = std::mem::take(&mut segs.ids);
                    let added = segs.add(
                        &mut self.interner,
                        values,
                        false,
                        &mut ids,
                        &self.value_type,
                    );
                    segs.ids = ids;
                    added?;
                }
                ActiveSegment::Keys { values, .. } => {
                    self.close_keys(DictKind::Keys, values, n, &mut segs)?;
                }
                ActiveSegment::Indices { values, .. } => {
                    self.close_keys(DictKind::Indices, values, n, &mut segs)?;
                }
            }
            Ok(())
        })();
        if let BatchBoundary::MultiSegment { segments, .. } = &mut self.boundary {
            *segments = Some(segs);
        }
        res?;
        self.start = self.len;
        Ok(())
    }

    /// [`Self::close_segment`] of `n` keys or indices of the active dictionary:
    /// each entry they select is interned once, and the slots take its id.
    fn close_keys(
        &mut self,
        kind: DictKind,
        values: SharedDict,
        n: usize,
        segments: &mut Segments,
    ) -> Result<()> {
        let local = self.interner.local.get_or_insert_with(FixedDictionary::new);
        local.clear();
        let mut ids = Vec::new();
        super::reserve(&mut ids, n)?;
        let range = values
            .len()
            .checked_sub(1)
            .map(|last| (0, u32::try_from(last).unwrap_or(u32::MAX)));
        match kind {
            DictKind::Keys => self.keys.intern(local, range, &mut ids)?,
            DictKind::Indices => local.intern(&self.indices, range, &mut ids)?,
        }
        self.keys.clear();
        self.indices.clear();
        if ids.len() != n {
            return Err(lost_slots(&self.what, ids.len(), n));
        }
        if values.is_empty() {
            // The slots of an empty dictionary are null: they hold no value
            segments.ids.resize(segments.ids.len() + n, 0);
            return Ok(());
        }
        // The entries the slots select, each once, in the order they first
        // occur
        let mut entries = Vec::new();
        super::reserve(&mut entries, local.len())?;
        entries.extend((0..local.len()).map(|k| local.value(k as u32) as usize));
        let used = take(values.values(), &entries, &self.value_type)?;
        let mut entry_ids = Vec::new();
        super::reserve(&mut entry_ids, entries.len())?;
        segments.add(
            &mut self.interner,
            used,
            true,
            &mut entry_ids,
            &self.value_type,
        )?;
        for &id in &ids {
            let id = entry_ids.get(id as usize).copied();
            segments
                .ids
                .push(id.ok_or_else(|| lost_slots(&self.what, 0, n))?);
        }
        Ok(())
    }

    /// Appends `n` slots with a value to the nested slot validity record.
    fn valid_slots(&mut self, n: usize) {
        if let BatchBoundary::MultiSegment { slots, .. } = &mut self.boundary {
            slots.push_valid_n(n);
        }
    }

    /// Appends `n` null placeholder slots to the nested slot validity record.
    fn null_slots(&mut self, n: usize) {
        if let BatchBoundary::MultiSegment { slots, .. } = &mut self.boundary {
            slots.push_null_n(n, 64);
        }
    }

    /// Appends the validity mask of `mask` to the nested slot validity record.
    fn slot_mask(&mut self, mask: BitSlice<'_>) {
        if let BatchBoundary::MultiSegment { slots, .. } = &mut self.boundary {
            slots.append_mask(mask, 64);
        }
    }

    /// Sets the keys of the batch from `ids` (see [`renumber`]); the ids
    /// of the values they select, in key order.
    fn keys_of(
        &mut self,
        ids: Vec<u32>,
        distinct: usize,
        held: Option<BitSlice<'_>>,
    ) -> Result<Vec<u32>> {
        let (keys, olds) = renumber(ids, distinct, held, &self.what)?;
        if olds.len() as u64 > self.keys.entries() {
            return Err(ParquetError::general_fmt(format_args!(
                "{}: {} distinct values in a batch overflow the keys; read with a wider key \
                 type or a smaller batch size",
                self.what,
                olds.len()
            )));
        }
        self.keys.set(&keys)?;
        Ok(olds)
    }

    /// Clears any buffered segment state without emitting a column.
    #[cold]
    #[inline(never)]
    fn reset_buffered(&mut self) {
        self.keys.clear();
        self.indices.clear();
        if matches!(self.active, ActiveSegment::Values) {
            let _ = self.inner.finish_ir(None);
        }
        self.active = ActiveSegment::LeadingNulls(0);
        self.len = 0;
        self.start = 0;
        if let BatchBoundary::MultiSegment { segments, slots } = &mut self.boundary {
            *segments = None;
            *slots = LazyValidity::default();
        }
    }

    /// Finalizes `self.keys` with `values` and `nulls`, resetting batch length
    /// counters and handling `Null`-typed or required empty-dictionary corners.
    #[inline(always)]
    fn finish_dict_column(
        &mut self,
        len: usize,
        nulls: Option<Validity>,
        values: SharedDict,
    ) -> Result<IrColumn> {
        self.len = 0;
        self.start = 0;

        if self.value_type == IrType::Null {
            // Every slot of a dictionary of nulls is logically null. When
            // unmasked (`nulls.is_none()`), keep a 1-slot Null table so key 0
            // stays valid without attaching a validity bitmap to a required node.
            self.keys.clear();
            self.keys.nulls(len)?;
            let dict_len = usize::from(len > 0 && nulls.is_none());
            let values = SharedDict::new(IrColumn::from_null(dict_len));
            return self.keys.finish(len, nulls, values);
        }
        let values = if len > 0 && nulls.is_none() && values.is_empty() {
            self.inner.nulls(1)?;
            SharedDict::new(self.inner.finish_ir(None)?)
        } else {
            values
        };
        self.keys.finish(len, nulls, values)
    }

    /// The dictionary column of the batch of `len` slots: see
    /// [`ValueDecoder::finish_ir`](super::ValueDecoder::finish_ir).
    #[inline]
    fn finish_batch(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        let len = self.len;
        check_nulls_len(len, nulls.as_ref())?;
        // The slots that hold a value: the valid ones, and of a required
        // leaf those not under a null struct
        let record = match &mut self.boundary {
            BatchBoundary::ShortReads => LazyValidity::default(),
            BatchBoundary::MultiSegment { slots, .. } => std::mem::take(slots),
        };
        let held = if let Some(nulls) = &nulls {
            Some(nulls.mask())
        } else {
            record.as_mixed_mask()
        };
        let has_segments = matches!(
            self.boundary,
            BatchBoundary::MultiSegment {
                segments: Some(_),
                ..
            }
        );
        let values = if !has_segments {
            match std::mem::replace(&mut self.active, ActiveSegment::LeadingNulls(0)) {
                ActiveSegment::LeadingNulls(_) => {
                    self.keys.nulls(len)?;
                    SharedDict::new(IrColumn::empty_for_type(&self.value_type)?)
                }
                ActiveSegment::Keys { values, .. } => values,
                ActiveSegment::Indices { page, values } => {
                    let indices = std::mem::take(&mut self.indices);
                    let (ids, distinct) = self.interner.indices(&indices, page.len)?;
                    let olds = self.keys_of(ids, distinct, held)?;
                    let mut entries = Vec::new();
                    super::reserve(&mut entries, olds.len())?;
                    entries.extend(olds.iter().map(|&o| self.interner.index(o)));
                    self.indices = indices;
                    self.indices.clear();
                    SharedDict::new(take(values.values(), &entries, &self.value_type)?)
                }
                ActiveSegment::Values => {
                    let values = self.inner.finish_ir(None)?;
                    SharedDict::new(self.pack(&values, held)?)
                }
            }
        } else {
            self.close_segment()?;
            let ActiveSegment::LeadingNulls(trailing_nulls) =
                std::mem::replace(&mut self.active, ActiveSegment::LeadingNulls(0))
            else {
                unreachable!()
            };
            let BatchBoundary::MultiSegment { segments, .. } = &mut self.boundary else {
                unreachable!()
            };
            let Segments {
                mut ids,
                values,
                distinct,
            } = segments.take().expect("checked open segments");
            super::reserve(&mut ids, trailing_nulls)?;
            ids.resize(ids.len() + trailing_nulls, 0);
            if ids.len() != len {
                return Err(lost_slots(&self.what, ids.len(), len));
            }
            let olds = self.keys_of(ids, distinct, held)?;
            SharedDict::new(gather(values, &olds, distinct, &self.value_type)?)
        };
        self.finish_dict_column(len, nulls, values)
    }

    /// Like [`Self::finish_batch`], but compacts buffered values, indices, or
    /// keys to `sel` before interning into the target key width so unselected
    /// rows cannot overflow narrow dictionary keys or waste interner work.
    #[inline(never)]
    fn finish_compacted_batch(
        &mut self,
        nulls: Option<Validity>,
        sel: SelectionView<'_>,
    ) -> Result<IrColumn> {
        let len = self.len;
        check_nulls_len(len, nulls.as_ref())?;
        if sel.len() != len {
            return Err(ParquetError::general_fmt(format_args!(
                "{}: selection length {} disagrees with {} buffered slots",
                self.what,
                sel.len(),
                len
            )));
        }
        let mask = match sel {
            SelectionView::All(_) => return self.finish_ir(nulls),
            SelectionView::Empty(_) => {
                self.reset_buffered();
                return self.keys.finish(
                    0,
                    None,
                    SharedDict::new(IrColumn::empty_for_type(&self.value_type)?),
                );
            }
            SelectionView::Mask(mask) => mask,
        };
        let out_len = mask.selected();
        if out_len == 0 {
            self.reset_buffered();
            return self.keys.finish(
                0,
                None,
                SharedDict::new(IrColumn::empty_for_type(&self.value_type)?),
            );
        }
        if out_len == len {
            return self.finish_ir(nulls);
        }
        let record = match &mut self.boundary {
            BatchBoundary::ShortReads => LazyValidity::default(),
            BatchBoundary::MultiSegment { slots, .. } => std::mem::take(slots),
        };
        let nulls = match nulls {
            Some(v) => compact_validity_view(v, sel)?,
            None => None,
        };
        let held_owned = if nulls.is_none()
            && let Some(m) = record.as_mixed_mask()
            && let Some(v) = Validity::from_mask(m)?
        {
            compact_validity_view(v, sel)?
        } else {
            None
        };
        let held = nulls.as_ref().or(held_owned.as_ref()).map(Validity::mask);
        let has_segments = matches!(
            self.boundary,
            BatchBoundary::MultiSegment {
                segments: Some(_),
                ..
            }
        );
        let values = if !has_segments {
            match std::mem::replace(&mut self.active, ActiveSegment::LeadingNulls(0)) {
                ActiveSegment::LeadingNulls(_) => {
                    self.keys.nulls(out_len)?;
                    SharedDict::new(IrColumn::empty_for_type(&self.value_type)?)
                }
                ActiveSegment::Keys { values, .. } => {
                    self.keys.compact(mask);
                    values
                }
                ActiveSegment::Indices { page, values } => {
                    let indices = std::mem::take(&mut self.indices);
                    let compacted = compact_u32_mask(&indices, mask)?;
                    let (ids, distinct) = self.interner.indices(&compacted, page.len)?;
                    let olds = self.keys_of(ids, distinct, held)?;
                    let mut entries = Vec::new();
                    super::reserve(&mut entries, olds.len())?;
                    entries.extend(olds.iter().map(|&o| self.interner.index(o)));
                    self.indices = indices;
                    self.indices.clear();
                    SharedDict::new(take(values.values(), &entries, &self.value_type)?)
                }
                ActiveSegment::Values => {
                    let raw_values = self.inner.finish_ir(None)?;
                    let compacted = compact_column_view(raw_values, &self.value_type, sel)?;
                    SharedDict::new(self.pack(&compacted, held)?)
                }
            }
        } else {
            self.close_segment()?;
            let ActiveSegment::LeadingNulls(trailing_nulls) =
                std::mem::replace(&mut self.active, ActiveSegment::LeadingNulls(0))
            else {
                unreachable!()
            };
            let BatchBoundary::MultiSegment { segments, .. } = &mut self.boundary else {
                unreachable!()
            };
            let Segments {
                mut ids,
                values,
                distinct,
            } = segments.take().expect("checked open segments");
            super::reserve(&mut ids, trailing_nulls)?;
            ids.resize(ids.len() + trailing_nulls, 0);
            if ids.len() != len {
                return Err(lost_slots(&self.what, ids.len(), len));
            }
            let compacted = compact_u32_mask(&ids, mask)?;
            let (compacted_ids, compacted_distinct) =
                self.interner.indices(&compacted, distinct)?;
            let olds = self.keys_of(compacted_ids, compacted_distinct, held)?;
            let mut orig_olds = Vec::new();
            super::reserve(&mut orig_olds, olds.len())?;
            orig_olds.extend(olds.iter().map(|&o| self.interner.index(o) as u32));
            SharedDict::new(gather(values, &orig_olds, distinct, &self.value_type)?)
        };
        self.finish_dict_column(out_len, nulls, values)
    }

    /// The keys of `values`, one per slot, and the dictionary of the
    /// distinct values of the slots `held` says hold one.
    fn pack(&mut self, values: &IrColumn, held: Option<BitSlice<'_>>) -> Result<IrColumn> {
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
            return Err(ParquetError::general_fmt(format_args!(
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
                return Err(ParquetError::general_fmt(format_args!(
                    "id {o} past the {at} values of a batch's dictionary"
                )));
            }
        }
    }
    take_from(&values, &picks, data_type)
}

/// Copies the entries of `src` selected by `mask` into a new `Vec<u32>`.
fn compact_u32_mask(src: &[u32], mask: MaskSlice<'_>) -> Result<Vec<u32>> {
    debug_assert_eq!(src.len(), mask.len());
    let mut out = Vec::new();
    super::reserve(&mut out, mask.selected())?;
    for run in mask.iter_runs() {
        out.extend_from_slice(&src[run]);
    }
    Ok(out)
}

/// The error of a batch of the column `what` whose slots and ids disagree,
/// which the code prevents.
fn lost_slots(what: &str, ids: usize, slots: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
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
    nulls: Option<BitSlice<'_>>,
    what: &str,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let past = |id: u32| {
        ParquetError::general_fmt(format_args!(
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

/// Records `array` for `most_built` in tests.
fn built(array: IrColumn) -> IrColumn {
    #[cfg(test)]
    MOST_BUILT.with(|m| m.set(m.get().max(test_buffer_size(&array))));
    array
}

#[cfg(test)]
fn test_buffer_size(col: &IrColumn) -> usize {
    match col.data() {
        IrData::Binary(leaf) => {
            leaf.offsets().buffer().as_raw().allocation_size() + leaf.values().allocation_size()
        }
        IrData::LargeBinary(leaf) => {
            leaf.offsets().buffer().as_raw().allocation_size() + leaf.values().allocation_size()
        }
        IrData::Utf8(leaf) => {
            leaf.offsets().buffer().as_raw().allocation_size() + leaf.values().allocation_size()
        }
        IrData::LargeUtf8(leaf) => {
            leaf.offsets().buffer().as_raw().allocation_size() + leaf.values().allocation_size()
        }
        IrData::BinaryView(leaf) => {
            leaf.views_buffer().as_raw().allocation_size()
                + leaf
                    .buffers()
                    .iter()
                    .map(RawBuf::allocation_size)
                    .sum::<usize>()
        }
        IrData::Utf8View(leaf) => {
            leaf.views_buffer().as_raw().allocation_size()
                + leaf
                    .buffers()
                    .iter()
                    .map(RawBuf::allocation_size)
                    .sum::<usize>()
        }
        other => other
            .as_fixed_raw()
            .map_or(0, |(raw, _, _)| raw.allocation_size()),
    }
}

/// The values of `array` at `positions`, in that order.
fn take(array: &IrColumn, positions: &[usize], data_type: &IrType) -> Result<IrColumn> {
    let mut spans: Vec<Span<'_>> = Vec::new();
    for &row in positions {
        if let Some(last) = spans.last_mut()
            && let Some((_, start)) = last.source
            && start + last.len == row
        {
            last.len += 1;
        } else {
            super::reserve(&mut spans, 1)?;
            spans.push(Span {
                source: Some((array, row)),
                len: 1,
            });
        }
    }
    Ok(built(gather_spans(data_type, false, &spans)?))
}

/// The values of `arrays` (of `data_type`) at `picks`, each an array and
/// a position in it, in that order.
fn take_from(
    arrays: &[IrColumn],
    picks: &[(usize, usize)],
    data_type: &IrType,
) -> Result<IrColumn> {
    let mut spans: Vec<Span<'_>> = Vec::new();
    let mut prev_idx: Option<usize> = None;
    for &(a, row) in picks {
        let source = arrays
            .get(a)
            .ok_or_else(|| ParquetError::general("missing dictionary source"))?;
        if prev_idx == Some(a)
            && let Some(last) = spans.last_mut()
            && let Some((_, start)) = last.source
            && start + last.len == row
        {
            last.len += 1;
        } else {
            super::reserve(&mut spans, 1)?;
            spans.push(Span {
                source: Some((source, row)),
                len: 1,
            });
            prev_idx = Some(a);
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
        let len = column.len();
        let off = column.offset();
        debug_assert!(matches!(column.data(), IrData::Null) || column.null_count() == 0);
        super::reserve(ids, len)?;
        match column.data() {
            IrData::Null => {
                ids.resize(ids.len() + len, 0);
                self.count = self.count.max(usize::from(len > 0));
                Ok(self.count)
            }
            IrData::Boolean { values: bits, .. } => {
                let bytes = bits.as_slice();
                for i in off..off + len {
                    let b = par1_ir::bit::get_bit(bytes, i);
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
                Ok(self.count)
            }
            IrData::Binary(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_offsets(leaf.offsets().as_slice(), leaf.values().as_bytes(), ids)?;
                Ok(d.len())
            }
            IrData::LargeBinary(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_offsets(leaf.offsets().as_slice(), leaf.values().as_bytes(), ids)?;
                Ok(d.len())
            }
            IrData::Utf8(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_offsets(leaf.offsets().as_slice(), leaf.values().as_bytes(), ids)?;
                Ok(d.len())
            }
            IrData::LargeUtf8(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_offsets(leaf.offsets().as_slice(), leaf.values().as_bytes(), ids)?;
                Ok(d.len())
            }
            IrData::BinaryView(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_views(leaf.as_slice(), leaf.buffers(), ids)?;
                Ok(d.len())
            }
            IrData::Utf8View(leaf) => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.intern_views(leaf.as_slice(), leaf.buffers(), ids)?;
                Ok(d.len())
            }
            other => match other.as_fixed_raw() {
                Some((raw, width, _)) if width != 0 => {
                    let w = width as usize;
                    let data = &raw.as_bytes()[off * w..(off + len) * w];
                    self.fixed(data, w, ids)
                }
                _ => Err(ParquetError::general("cannot intern this column layout")),
            },
        }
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

impl super::sealed::Sealed for DictFamily {}

/// Opens lifetime-free dictionary key cursor state over `section`.
fn open_dict_keys(
    e: Encoding,
    section: &[u8],
    dictionary: &mut Dictionary,
    pages: &mut Pages,
) -> Result<IndicesState<DictPage>> {
    let ctx = DictCtl::new(dictionary, pages);
    indices(e, section, ctx, |body, len| {
        Ok(DictPage {
            body: body.clone(),
            len,
            values: OnceLock::new(),
        })
    })
    .expect("matched dictionary encoding")
}

impl DynValueDecoder for DictFamily {
    fn open_values(
        &mut self,
        encoding: EncodingCode,
        section: &[u8],
        dictionary: &mut Dictionary,
        pages: &mut Pages,
    ) -> Result<ErasedValues> {
        match known(encoding)? {
            e @ (Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY) => {
                let ix = open_dict_keys(e, section, dictionary, pages)?;
                Ok(ErasedValues::new(DictPageValues::Keys(ix)))
            }
            _ => {
                let mut none = Dictionary::new();
                let inner = self
                    .inner
                    .open_values(encoding, section, &mut none, pages)?;
                Ok(ErasedValues::new(DictPageValues::Inner(inner)))
            }
        }
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.reserve = rows;
        match &self.active {
            ActiveSegment::LeadingNulls(_) => Ok(()),
            ActiveSegment::Keys { .. } => self.keys.reserve(rows),
            ActiveSegment::Indices { .. } => super::reserve(&mut self.indices, rows),
            ActiveSegment::Values => self.inner.reserve(rows),
        }
    }

    fn dense(&mut self, values: &mut ErasedValues, page: &PageCtl<'_>, n: usize) -> Result<usize> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let taken = match values {
            DictPageValues::Keys(ix) => {
                let dict = Arc::clone(&ix.dict);
                let section = rest(page.buffer().as_slice(), page.values_start());
                match self.enter_dict(&dict)? {
                    None => 0,
                    Some(DictKind::Keys) => {
                        let mut indices = ix.indices.bind(section);
                        self.keys.decode(&mut indices, dict.len, n)?;
                        n
                    }
                    Some(DictKind::Indices) => {
                        let start = self.indices.len();
                        ix.indices.bind(section).decode_checked(
                            n,
                            dict.len as u32,
                            &mut self.indices,
                        )?;
                        dict.check(&self.indices[start..])?;
                        n
                    }
                }
            }
            DictPageValues::Inner(v) => match self.enter_values()? {
                true => self.inner.dense(v, page, n)?,
                false => 0,
            },
        };
        self.valid_slots(taken);
        self.len += taken;
        Ok(taken)
    }

    fn spaced(
        &mut self,
        values: &mut ErasedValues,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let taken = match values {
            DictPageValues::Keys(ix) => {
                let dict = Arc::clone(&ix.dict);
                let section = rest(page.buffer().as_slice(), page.values_start());
                let validity = slots.validity(slots.len())?;
                match self.enter_dict(&dict)? {
                    None => 0,
                    Some(DictKind::Keys) => {
                        let mut indices = ix.indices.bind(section);
                        self.keys.decode_spaced(&mut indices, dict.len, &validity)?;
                        slots.len()
                    }
                    Some(DictKind::Indices) => {
                        let start = self.indices.len();
                        let bound = dict.len as u32;
                        ix.indices.bind(section).decode_checked(
                            validity.valid_count(),
                            bound,
                            &mut self.indices,
                        )?;
                        dict.check(&self.indices[start..])?;
                        spread_in_place(&mut self.indices, start, &validity)?;
                        slots.len()
                    }
                }
            }
            DictPageValues::Inner(v) => match self.enter_values()? {
                true => self.inner.spaced(v, page, slots)?,
                false => 0,
            },
        };
        self.slot_mask(slots.mask().window(0, taken)?);
        self.len += taken;
        Ok(taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        match &mut self.active {
            ActiveSegment::LeadingNulls(nulls) => *nulls += n,
            ActiveSegment::Keys { .. } => self.keys.nulls(n)?,
            ActiveSegment::Indices { .. } => {
                super::reserve(&mut self.indices, n)?;
                self.indices.resize(self.indices.len() + n, 0);
            }
            ActiveSegment::Values => self.inner.nulls(n)?,
        }
        self.null_slots(n);
        self.len += n;
        Ok(())
    }

    fn skip(&mut self, values: &mut ErasedValues, section: &[u8], n: usize) -> Result<()> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(ix) => ix.indices.bind(section).skip(n),
            DictPageValues::Inner(v) => self.inner.skip(v, section, n),
        }
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        self.finish_batch(nulls)
    }

    fn finish_compacted_ir(
        &mut self,
        nulls: Option<Validity>,
        _data_type: &IrType,
        sel: SelectionView<'_>,
    ) -> Result<IrColumn> {
        self.finish_compacted_batch(nulls, sel)
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        self.inner.dictionary_column(body, n)
    }

    fn is_dictionary(&self, values: &ErasedValues) -> bool {
        let values = values
            .downcast_ref::<DictPageValues>()
            .expect("page values type matches DictFamily");
        matches!(values, DictPageValues::Keys(_))
    }

    fn replace_dictionary_indices(&self, values: &mut ErasedValues, indices: HybridState) -> bool {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(ix) => {
                ix.indices = indices;
                true
            }
            DictPageValues::Inner(_) => false,
        }
    }

    fn match_dict_page(
        &self,
        values: &mut ErasedValues,
        section: &[u8],
        levels: &mut BoundLevel<'_>,
        demand: PageExtent<'_>,
        peek: bool,
        ctl: &mut DictMatchCtl<'_>,
    ) -> Result<Option<usize>> {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(ix) => {
                let mut indices = ix.indices.bind(section);
                match_dict_extent(levels, &mut indices, demand, peek, ctl).map(Some)
            }
            DictPageValues::Inner(_) => Ok(None),
        }
    }

    fn plain_pos(&self, values: &ErasedValues) -> Option<usize> {
        let values = values
            .downcast_ref::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(_) => None,
            DictPageValues::Inner(v) => self.inner.plain_pos(v),
        }
    }

    fn set_plain_pos(&self, values: &mut ErasedValues, new_pos: usize) -> bool {
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        match values {
            DictPageValues::Keys(_) => false,
            DictPageValues::Inner(v) => self.inner.set_plain_pos(v, new_pos),
        }
    }

    fn select_page(
        &mut self,
        values: &mut ErasedValues,
        ctl: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        debug_assert!(
            matches!(self.boundary, BatchBoundary::ShortReads),
            "select_page is flat-leaf only"
        );
        let values = values
            .downcast_mut::<DictPageValues>()
            .expect("page values type matches DictFamily");
        let batch_before = ctl.batch.len();
        let outcome = match values {
            DictPageValues::Keys(ix) => {
                let dict = Arc::clone(&ix.dict);
                let page = ctl.page;
                let section = rest(page.buffer().as_slice(), page.values_start());
                match self.enter_dict(&dict)? {
                    None => MaskedStep::Done(0),
                    Some(DictKind::Keys) => {
                        self.keys.reserve(ctl.sel.selected())?;
                        let dict_len = dict.len;
                        let mut indices = ix.indices.bind(section);
                        let mut state = (&mut self.keys, &mut indices);
                        select_page_via_decode_masked_with(
                            &mut state,
                            ctl,
                            |(_, indices), n| indices.skip(n),
                            |(keys, _), n| keys.nulls(n),
                            |(keys, indices), mask, dctl| {
                                let start = keys.len();
                                let taken = select_dict_values::<false>(
                                    &mask.vals,
                                    indices,
                                    dict_len,
                                    dctl.scratch_keys,
                                    |k| {
                                        keys.push_index(k)?;
                                        Ok(DictEmit::Continue)
                                    },
                                )?;
                                finish_masked_slots(mask, dctl, taken, |slots, _| {
                                    keys.spread(start, slots)
                                })
                            },
                        )?
                    }
                    Some(DictKind::Indices) => {
                        super::reserve(&mut self.indices, ctl.sel.selected())?;
                        let mut indices = ix.indices.bind(section);
                        let mut state = (&mut self.indices, &mut indices);
                        select_page_via_decode_masked_with(
                            &mut state,
                            ctl,
                            |(_, indices), n| indices.skip(n),
                            |(out, _), n| {
                                super::reserve(out, n)?;
                                out.resize(out.len() + n, 0);
                                Ok(())
                            },
                            |(out, indices), mask, dctl| {
                                let start = out.len();
                                let taken = select_dict_values::<false>(
                                    &mask.vals,
                                    indices,
                                    dict.len,
                                    dctl.scratch_keys,
                                    |k| {
                                        dict.check(&[k])?;
                                        out.push(k);
                                        Ok(DictEmit::Continue)
                                    },
                                )?;
                                finish_masked_slots(mask, dctl, taken, |slots, _| {
                                    spread_in_place(out, start, &slots.validity(slots.len())?)?;
                                    Ok(slots.len())
                                })
                            },
                        )?
                    }
                }
            }
            DictPageValues::Inner(v) => {
                if !self.enter_values()? {
                    MaskedStep::Done(0)
                } else {
                    self.inner.select_page(v, ctl)?
                }
            }
        };
        if let MaskedStep::Done(_) = outcome {
            self.len += ctl.batch.len() - batch_before;
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selection::WindowSelection;
    use crate::value::fixed::{Fixed, Native};
    use arrow_buffer::BooleanBuffer;
    use par1_ir::buffer::RawBuf;

    fn i32_dict_family(short_reads: bool) -> DictFamily {
        let inner = Box::new(Fixed::new(Native::<i32>::new(), IrType::Int32, |s| {
            s.into_raw()
        }));
        DictFamily::new(
            inner,
            KeyBuf::from_dict_key(DictKey::I8),
            IrType::Int32,
            short_reads,
            Arc::from("col as Dict(Int8, Int32)"),
        )
    }

    fn dict_i8_i32_type() -> IrType {
        IrType::Dict {
            key: DictKey::I8,
            value: Box::new(IrType::Int32),
            ordered: false,
        }
    }

    fn i32_ir_col(vals: &[i32]) -> IrColumn {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        IrColumn::from_fixed(&IrType::Int32, RawBuf::from_vec(bytes), 0, vals.len(), None).unwrap()
    }

    fn unpack_i32_dict(col: &IrColumn) -> Vec<Option<i32>> {
        let IrData::Dict(d) = col.data() else {
            panic!("expected Dict");
        };
        let par1_ir::column::DictKeysRef::I8(keys) = d.keys_ref() else {
            panic!("expected I8 keys");
        };
        let (raw, width, _) = d.values().values().data().as_fixed_raw().unwrap();
        assert_eq!(width, 4);
        let bytes = raw.as_bytes();
        let off = d.values().values().offset();
        (0..col.len())
            .map(|i| {
                if col.mask().is_some_and(|m| !m.is_valid(i)) {
                    None
                } else {
                    let k = keys[i] as usize;
                    let start = (off + k) * 4;
                    Some(i32::from_le_bytes(
                        bytes[start..start + 4].try_into().unwrap(),
                    ))
                }
            })
            .collect()
    }

    fn make_sel(bits: &[bool]) -> WindowSelection {
        WindowSelection::from_boolean_buffer(&BooleanBuffer::from(bits.to_vec()))
    }

    #[test]
    fn finish_compacted_covers_all_active_segments_and_selection_views() {
        let dict_ty = dict_i8_i32_type();

        // 1. ActiveSegment::LeadingNulls with mixed mask and Empty selection.
        let mut fam = i32_dict_family(true);
        fam.nulls(6).unwrap();
        let mut bits = par1_ir::BitBuilder::new(6);
        bits.append_n(6, false);
        let all_null = Validity::from_bit_buf(bits.finish_bit_buf());
        let sel = make_sel(&[true, false, true, false, false, true]);
        let col = fam
            .finish_compacted_ir(all_null, &dict_ty, sel.as_view())
            .unwrap();
        assert_eq!(unpack_i32_dict(&col), vec![None, None, None]);

        fam.nulls(4).unwrap();
        let col = fam
            .finish_compacted_ir(None, &dict_ty, SelectionView::Empty(4))
            .unwrap();
        assert!(col.is_empty());

        // 2. ActiveSegment::Keys compacted in place via KeyBuf::compact.
        let small_dict = Arc::new(DictPage {
            body: PageBuffer::borrowed(bytes::Bytes::new()),
            len: 4,
            values: OnceLock::new(),
        });
        let small_shared = SharedDict::new(i32_ir_col(&[10, 20, 30, 40]));
        fam.active = ActiveSegment::Keys {
            page: small_dict,
            values: small_shared,
        };
        fam.keys.set(&[0, 1, 2, 3, 2, 0]).unwrap();
        fam.len = 6;
        let sel = make_sel(&[false, true, false, true, true, false]);
        let col = fam
            .finish_compacted_ir(None, &dict_ty, sel.as_view())
            .unwrap();
        assert_eq!(unpack_i32_dict(&col), vec![Some(20), Some(40), Some(30)]);

        // 3. ActiveSegment::Indices with 200 distinct entries (> Int8 max 128):
        //    selecting 4 entries must succeed without overflowing Int8 keys.
        let big_vals: Vec<i32> = (0..200).collect();
        let big_dict = Arc::new(DictPage {
            body: PageBuffer::borrowed(bytes::Bytes::new()),
            len: 200,
            values: OnceLock::new(),
        });
        let big_shared = SharedDict::new(i32_ir_col(&big_vals));
        fam.active = ActiveSegment::Indices {
            page: big_dict,
            values: big_shared,
        };
        fam.indices = (0..200u32).collect();
        fam.len = 200;
        let bits: Vec<bool> = (0..200).map(|i| matches!(i, 0 | 50 | 150 | 199)).collect();
        let sel = make_sel(&bits);
        let col = fam
            .finish_compacted_ir(None, &dict_ty, sel.as_view())
            .unwrap();
        assert_eq!(
            unpack_i32_dict(&col),
            vec![Some(0), Some(50), Some(150), Some(199)]
        );

        // 4. MultiSegment (short_reads = false) with 200 buffered ids across
        //    segments compacted down to 3 surviving entries.
        let mut multi = i32_dict_family(false);
        let seg1 = Arc::new(DictPage {
            body: PageBuffer::borrowed(bytes::Bytes::new()),
            len: 100,
            values: OnceLock::new(),
        });
        let seg1_shared = SharedDict::new(i32_ir_col(&(0..100).collect::<Vec<_>>()));
        multi.active = ActiveSegment::Indices {
            page: seg1,
            values: seg1_shared,
        };
        multi.indices = (0..100u32).collect();
        multi.len = 100;
        multi.valid_slots(100);
        multi.close_segment().unwrap();
        let seg2 = Arc::new(DictPage {
            body: PageBuffer::borrowed(bytes::Bytes::new()),
            len: 100,
            values: OnceLock::new(),
        });
        let seg2_shared = SharedDict::new(i32_ir_col(&(100..200).collect::<Vec<_>>()));
        multi.active = ActiveSegment::Indices {
            page: seg2,
            values: seg2_shared,
        };
        multi.indices = (0..100u32).collect();
        multi.len = 200;
        multi.valid_slots(100);
        let bits: Vec<bool> = (0..200).map(|i| matches!(i, 5 | 105 | 195)).collect();
        let sel = make_sel(&bits);
        let col = multi
            .finish_compacted_ir(None, &dict_ty, sel.as_view())
            .unwrap();
        assert_eq!(unpack_i32_dict(&col), vec![Some(5), Some(105), Some(195)]);

        // 5. Selection length mismatch returns an error cleanly.
        fam.nulls(3).unwrap();
        assert!(
            fam.finish_compacted_ir(None, &dict_ty, SelectionView::All(2))
                .is_err()
        );
    }
}
