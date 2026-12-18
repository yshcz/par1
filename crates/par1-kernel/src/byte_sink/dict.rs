//! Validated byte-array and byte-view dictionaries backed by `par1-ir` leaves.

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::Scalar;
use par1_ir::{
    BinaryValues, BinaryViews, IrBuf, Offset, Offsets as IrOffsets, RawBuf, Utf8Values, Utf8Views,
};

use super::errors::{
    ByteInput, OffsetLeaf, ViewLeaf, check_emitted_view_offsets, too_many_view_buffers,
};
use crate::gather_table::check_max;

fn uniform_width<O: Offset>(offsets: &[O]) -> Option<usize> {
    let [a, b, ..] = offsets else {
        return None;
    };
    let first = b.as_usize().wrapping_sub(a.as_usize());
    let equal = offsets
        .windows(2)
        .all(|w| w[1].as_usize().wrapping_sub(w[0].as_usize()) == first);
    (equal && first > 0).then_some(first)
}

/// A dictionary of byte-array values `values[offsets[i]..offsets[i + 1]]`
/// backed by a `par1-ir` leaf carrying monotonic-offset and optional UTF-8
/// guarantees.
#[derive(Debug, Clone)]
pub struct OffsetDictionary<O: Offset + Scalar> {
    leaf: OffsetLeaf<O>,
    values: IrBuf<u8>,
    width: Option<usize>,
}

impl<O: Offset + Scalar> OffsetDictionary<O> {
    /// Wraps a finished [`OffsetLeaf`] without re-scanning its bytes.
    pub fn from_leaf(leaf: OffsetLeaf<O>) -> Result<Self> {
        let bin = match &leaf {
            OffsetLeaf::Utf8(v) => v.as_binary(),
            OffsetLeaf::Binary(v) => v,
        };
        let width = uniform_width(bin.offsets().as_slice());
        let values = bin
            .values()
            .clone()
            .try_into_typed::<u8>()
            .map_err(|e| ParquetError::invalid_input(e.to_string()))?;
        Ok(Self {
            leaf,
            values,
            width,
        })
    }

    fn build(offsets: Vec<O>, values: IrBuf<u8>, utf8: bool) -> Result<Self> {
        let oob = || ParquetError::invalid_input("dictionary offsets out of its values");
        let len = offsets.len().checked_sub(1).ok_or_else(oob)?;
        let ir_off = IrOffsets::try_new(IrBuf::from_vec(offsets), 0, len).map_err(|_| oob())?;
        let raw = values.clone().into_raw();
        let leaf = if utf8 {
            OffsetLeaf::Utf8(
                Utf8Values::try_new(ir_off, raw)
                    .map_err(|e| ParquetError::invalid_input(e.to_string()))?,
            )
        } else {
            OffsetLeaf::Binary(BinaryValues::try_new(ir_off, raw).map_err(|_| oob())?)
        };
        Self::from_leaf(leaf)
    }

    /// Builds a binary dictionary after checking offsets ascend within `values`.
    pub fn try_new(offsets: Vec<O>, values: impl Into<IrBuf<u8>>) -> Result<Self> {
        Self::build(offsets, values.into(), false)
    }

    /// Builds a UTF-8 dictionary after checking offsets ascend within `values`
    /// and every entry is valid UTF-8 on character boundaries.
    pub fn try_new_utf8(offsets: Vec<O>, values: impl Into<IrBuf<u8>>) -> Result<Self> {
        Self::build(offsets, values.into(), true)
    }

    #[inline(always)]
    fn as_binary(&self) -> &BinaryValues<O> {
        match &self.leaf {
            OffsetLeaf::Utf8(v) => v.as_binary(),
            OffsetLeaf::Binary(v) => v,
        }
    }

    /// Number of entries in the dictionary.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.offsets().len() - 1
    }

    /// Whether the dictionary has no entries.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether every dictionary entry has been validated as UTF-8.
    #[inline(always)]
    pub fn is_utf8(&self) -> bool {
        matches!(self.leaf, OffsetLeaf::Utf8(_))
    }

    /// Offset buffer delimiting each dictionary entry in [`Self::values`].
    #[inline(always)]
    pub fn offsets(&self) -> &[O] {
        self.as_binary().offsets().as_slice()
    }

    /// Concatenated raw bytes of all dictionary entries.
    #[inline(always)]
    pub fn values(&self) -> &[u8] {
        self.values.bytes()
    }

    /// Equal byte width shared by all entries when non-empty and uniform.
    #[inline(always)]
    pub(crate) fn width(&self) -> Option<usize> {
        self.width
    }

    /// Takes ownership of the offsets and their shared data buffer.
    pub fn into_parts(self) -> (Vec<O>, IrBuf<u8>) {
        let (offsets, _) = match self.leaf {
            OffsetLeaf::Utf8(v) => v.into_parts(),
            OffsetLeaf::Binary(v) => v.into_parts(),
        };
        let (buf, _, _) = offsets.into_parts();
        let offsets = buf.try_into_vec().unwrap_or_else(|b| b.as_slice().to_vec());
        (offsets, self.values)
    }

    /// Clones the shared backing [`IrBuf<u8>`].
    #[inline(always)]
    pub(crate) fn values_buf(&self) -> IrBuf<u8> {
        self.values.clone()
    }

    /// Returns entry `key` carrying a `&str` UTF-8 witness when `self.is_utf8()`.
    #[inline(always)]
    pub(crate) fn entry(&self, key: u32) -> Result<ByteInput<'_>> {
        check_max(key, self.len())?;
        Ok(match &self.leaf {
            OffsetLeaf::Utf8(v) => ByteInput::Str(v.value(key as usize)),
            OffsetLeaf::Binary(v) => ByteInput::Raw(v.value(key as usize)),
        })
    }

    /// Returns `(dict_bytes, width, total_bytes)` when `self` has a supported
    /// uniform width and `n` values fit within `room`.
    #[inline]
    pub(super) fn equal_width_slice(&self, n: usize, room: usize) -> Option<(&[u8], usize, usize)> {
        let width = self.width()?;
        assert!(!self.is_empty());
        let bytes = n
            .checked_mul(width)
            .filter(|&b| matches!(width, 2 | 4 | 8 | 12 | 16 | 32) && n > 0 && b <= room)?;
        let start = self.offsets()[0].as_usize();
        Some((
            &self.values()[start..start + self.len() * width],
            width,
            bytes,
        ))
    }
}

/// A dictionary of byte arrays stored as validated 16-byte views backed by a
/// `par1-ir` view leaf.
#[derive(Debug, Clone)]
pub struct ViewDictionary {
    leaf: ViewLeaf,
    buffers: Vec<IrBuf<u8>>,
}

impl ViewDictionary {
    /// Wraps a finished [`ViewLeaf`] without re-validating its descriptors.
    pub fn from_leaf(leaf: ViewLeaf) -> Result<Self> {
        let raw_bufs = match &leaf {
            ViewLeaf::Utf8(v) => v.as_binary().buffers(),
            ViewLeaf::Binary(v) => v.buffers(),
        };
        let mut buffers = Vec::with_capacity(raw_bufs.len());
        for b in raw_bufs {
            buffers.push(
                b.clone()
                    .try_into_typed::<u8>()
                    .map_err(|e| ParquetError::invalid_input(e.to_string()))?,
            );
        }
        Ok(Self { leaf, buffers })
    }

    fn build(views: Vec<u128>, buffers: Vec<IrBuf<u8>>, utf8: bool) -> Result<Self> {
        let len = views.len();
        let raw_bufs: Box<[RawBuf]> = buffers.iter().cloned().map(IrBuf::into_raw).collect();
        let ir_views = IrBuf::from_vec(views);
        let leaf = if utf8 {
            ViewLeaf::Utf8(
                Utf8Views::try_new(ir_views, raw_bufs, 0, len)
                    .map_err(|e| ParquetError::invalid_input(e.to_string()))?,
            )
        } else {
            ViewLeaf::Binary(
                BinaryViews::try_new(ir_views, raw_bufs, 0, len)
                    .map_err(|e| ParquetError::invalid_input(e.to_string()))?,
            )
        };
        Ok(Self { leaf, buffers })
    }

    /// Builds a binary view dictionary after checking every view descriptor.
    pub fn try_new(views: Vec<u128>, buffers: Vec<IrBuf<u8>>) -> Result<Self> {
        Self::build(views, buffers, false)
    }

    /// Builds a UTF-8 view dictionary after checking every descriptor and UTF-8 bytes.
    pub fn try_new_utf8(views: Vec<u128>, buffers: Vec<IrBuf<u8>>) -> Result<Self> {
        Self::build(views, buffers, true)
    }

    #[inline(always)]
    fn as_binary(&self) -> &BinaryViews {
        match &self.leaf {
            ViewLeaf::Utf8(v) => v.as_binary(),
            ViewLeaf::Binary(v) => v,
        }
    }

    /// Whether every entry in this dictionary has been validated as UTF-8.
    #[inline(always)]
    pub fn is_utf8(&self) -> bool {
        matches!(self.leaf, ViewLeaf::Utf8(_))
    }

    /// Number of entries in the dictionary.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.views().len()
    }

    /// Whether the dictionary has no entries.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.views().is_empty()
    }

    /// Byte view descriptors for each dictionary entry.
    #[inline(always)]
    pub fn views(&self) -> &[u128] {
        self.as_binary().as_slice()
    }

    /// Takes ownership of the descriptors and their shared data buffers.
    pub fn into_parts(self) -> (Vec<u128>, Vec<IrBuf<u8>>) {
        let (views, _, _, _) = match self.leaf {
            ViewLeaf::Utf8(v) => v.into_parts(),
            ViewLeaf::Binary(v) => v.into_parts(),
        };
        let views = views
            .try_into_vec()
            .unwrap_or_else(|b| b.as_slice().to_vec());
        (views, self.buffers)
    }

    /// The shared data buffers referenced by out-of-line dictionary views.
    #[inline(always)]
    pub fn buffers(&self) -> &[IrBuf<u8>] {
        &self.buffers
    }

    /// Resolves `(base_slot, shift_hi, needs_append)` for registering `self.buffers()`.
    #[inline]
    pub(super) fn resolve_base(
        &self,
        cached_base: Option<u32>,
        slots_len: usize,
        slot_matches: impl Fn(u32, &[u8]) -> bool,
    ) -> Result<(u32, u128, bool)> {
        let bufs = self.buffers();
        if bufs.is_empty() {
            return Ok((0, 0, false));
        }
        if bufs
            .iter()
            .any(|b| b.len() > par1_ir::values::MAX_VIEW_OFFSET)
        {
            check_emitted_view_offsets(self.views())?;
        }
        if let Some(b) = cached_base
            && bufs.iter().enumerate().all(|(i, buf)| {
                u32::try_from(i)
                    .ok()
                    .and_then(|d| b.checked_add(d))
                    .is_some_and(|s| slot_matches(s, buf.bytes()))
            })
        {
            return Ok((b, u128::from(b) << 64, false));
        }
        let b =
            par1_ir::values::checked_view_buf_index(slots_len).ok_or_else(too_many_view_buffers)?;
        slots_len
            .checked_add(bufs.len() - 1)
            .and_then(par1_ir::values::checked_view_buf_index)
            .ok_or_else(too_many_view_buffers)?;
        Ok((b, u128::from(b) << 64, true))
    }
}
