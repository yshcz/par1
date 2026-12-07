//! Byte-array offset dictionary and byte-copying dictionary gather kernels.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::buffer::SharedBuffer;

use crate::bitpack::Lane;
use crate::buffers::{ByteOut, as_uninit, offset_room, reserve};
use crate::rle::{HybridDecoder, Run};

use super::{BLOCK, ViewDictionary, check_indices, check_max, decode_dict_fixed, eof};

/// A dictionary of byte array values, `values[offsets[i]..offsets[i + 1]]`,
/// whose offsets are checked once.
#[derive(Debug, Clone)]
pub struct OffsetDictionary<O: Offset> {
    offsets: Vec<O>,
    values: SharedBuffer,
    /// The length of every value, if they all have the same, of at least
    /// one byte.
    pub(super) width: Option<usize>,
}

impl<O: Offset> OffsetDictionary<O> {
    /// The dictionary of `offsets` into `values`, such as those
    /// [`crate::plain::decode_bytes::decode_offsets`] decodes from a dictionary
    /// page, or an error unless there is at least one offset and the offsets
    /// ascend within `values`.
    pub fn try_new(offsets: Vec<O>, values: impl Into<SharedBuffer>) -> Result<Self> {
        let values = values.into();
        // A negative offset is above any length as a `usize`
        let first = match &*offsets {
            [a, b, ..] => b.as_usize().wrapping_sub(a.as_usize()),
            _ => 0,
        };
        let (ascending, equal) = offsets.windows(2).fold((true, true), |(ok, eq), w| {
            let (a, b) = (w[0].as_usize(), w[1].as_usize());
            (ok & (a <= b), eq & (b.wrapping_sub(a) == first))
        });
        if !ascending || offsets.last().is_none_or(|o| o.as_usize() > values.len()) {
            return Err(ParquetError::InvalidInput(
                "dictionary offsets out of its values".to_string(),
            ));
        }
        Ok(Self {
            offsets,
            values,
            width: (equal && first > 0).then_some(first),
        })
    }

    /// Number of entries in the dictionary.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Whether the dictionary has no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Offset buffer delimiting each dictionary entry in [`Self::values`].
    pub fn offsets(&self) -> &[O] {
        &self.offsets
    }

    /// Concatenated raw bytes of all dictionary entries.
    pub fn values(&self) -> &[u8] {
        self.values.bytes()
    }

    /// Takes ownership of the offsets and their shared data buffer.
    pub fn into_parts(self) -> (Vec<O>, SharedBuffer) {
        (self.offsets, self.values)
    }

    /// The offsets and the values, as slices that a loop keeps in registers
    /// while it stores bytes, which may alias the fields of `self`.
    #[inline(always)]
    pub(super) fn parts(&self) -> Parts<'_, O> {
        Parts {
            offsets: &self.offsets,
            values: self.values.bytes(),
        }
    }

    /// The same dictionary as views into its values buffer, the only buffer
    /// of the result, or an error if a value of more than 12 bytes starts past
    /// `u32::MAX`.
    pub fn to_views(&self) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        reserve(&mut views, self.len())?;
        let values = self.values();
        for w in self.offsets.windows(2) {
            let (start, end) = (w[0].as_usize(), w[1].as_usize());
            let v = &values[start..end];
            let view = if v.len() <= 12 {
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());
                b[4..4 + v.len()].copy_from_slice(v);
                u128::from_le_bytes(b)
            } else {
                let (Ok(at), Ok(len)) = (u32::try_from(start), u32::try_from(v.len())) else {
                    return Err(ParquetError::General(format!(
                        "dictionary value at {start} past the u32 offsets of views"
                    )));
                };
                let head = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                u128::from(len) | (u128::from(head) << 32) | (u128::from(at) << 96)
            };
            views.push(view);
        }
        Ok(ViewDictionary {
            views,
            buffers: vec![self.values.clone()],
        })
    }
}

/// The offsets and values of an [`OffsetDictionary`].
#[derive(Clone, Copy)]
pub(super) struct Parts<'a, O> {
    offsets: &'a [O],
    values: &'a [u8],
}

impl<O: Offset> Parts<'_, O> {
    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The bytes of `values` from the start of value `i`, and its length.
    ///
    /// # Safety
    ///
    /// `i` is below `self.len()`.
    #[inline(always)]
    unsafe fn value_unchecked(&self, i: u32) -> (&[u8], usize) {
        let i = i as usize;
        // SAFETY: `i + 1` is an offset, as the caller guarantees, and the
        // offsets ascend within `values`, as `OffsetDictionary::try_new`
        // checked
        unsafe {
            let start = self.offsets.get_unchecked(i).as_usize();
            let end = self.offsets.get_unchecked(i + 1).as_usize();
            (self.values.get_unchecked(start..), end - start)
        }
    }

    /// [`Self::value_unchecked`], or an error if `i` is out of range.
    #[inline(always)]
    fn value(&self, i: u32) -> Result<(&[u8], usize)> {
        check_max(i, self.len())?;
        // SAFETY: `i < self.len()`
        Ok(unsafe { self.value_unchecked(i) })
    }
}

/// Appends the values of `dict` that the indices of `indices` select to an
/// offsets buffer and a values buffer, copying their bytes, as many as fit: at
/// most `max_bytes` bytes of values in all, and offsets that fit `O`. Returns
/// the number of indices taken, fewer than `indices.len()` only if the next
/// value does not fit.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that offset
/// first.
pub fn gather_bytes<D: Offset, O: Offset>(
    dict: &OffsetDictionary<D>,
    indices: &[u32],
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    check_indices(indices, dict.len())?;
    let dict = dict.parts();
    let mut out = ByteOut::new(offsets, values, indices.len(), max_bytes)?;
    for &i in indices {
        // SAFETY: every index is below `dict.len()`
        let (src, len) = unsafe { dict.value_unchecked(i) };
        if !out.push(src, len)? {
            break;
        }
    }
    Ok(out.finish())
}

/// [`decode_dict_bytes`] of a dictionary whose values all have `width`
/// bytes, when the `n` values fit: their bytes gathered as those of a
/// `FIXED_LEN_BYTE_ARRAY` dictionary ([`decode_dict_fixed`], for the widths
/// it gathers as arrays) and offsets a multiple of `width` apart. `None`
/// when it does not apply, and nothing changed.
fn decode_equal_width<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: &OffsetDictionary<D>,
    width: usize,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<Option<usize>> {
    let base = values.len();
    let fits = n
        .checked_mul(width)
        .is_some_and(|bytes| bytes <= offset_room::<O>(base, max_bytes));
    let stale = offsets.last().is_some_and(|o| o.as_usize() != base);
    if !matches!(width, 2 | 4 | 8 | 12 | 16 | 32) || !fits || stale || n == 0 {
        return Ok(None);
    }
    let had = offsets.len();
    reserve(offsets, n.saturating_add(usize::from(had == 0)))?;
    // The values of the dictionary back to back, from its first offset
    let start = dict.offsets[0].as_usize();
    let bytes = &dict.values()[start..start + dict.len() * width];
    decode_dict_fixed(indices, bytes, width, n, values)?;
    if had == 0 {
        offsets.push(O::usize_as(base));
    }
    // Within `O`, as `base + n * width` fits it
    offsets.extend((1..=n).map(|k| O::usize_as(base + k * width)));
    Ok(Some(n))
}

/// Appends the values of `dict` that the next `n` indices of `indices` select
/// to an offsets buffer and a values buffer, as many as fit, as
/// [`gather_bytes`] does, and returns their number. The indices not taken are
/// left in `indices`.
pub fn decode_dict_bytes<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    if let Some(width) = dict.width
        && let Some(taken) =
            decode_equal_width(indices, dict, width, n, max_bytes, offsets, values)?
    {
        return Ok(taken);
    }
    let dict = dict.parts();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2
        return unsafe { gather_dict_bytes_avx2(indices, dict, n, max_bytes, offsets, values) };
    }
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

/// [`gather_dict_bytes`] compiled for AVX2, whose 32-byte moves copy a
/// value of more than 16 bytes in half the moves of SSE2.
///
/// # Safety
///
/// The CPU has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn gather_dict_bytes_avx2<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: Parts<'_, D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

/// [`decode_dict_bytes`] a value at a time, for any dictionary.
#[inline(always)]
pub(super) fn gather_dict_bytes<D: Offset, O: Offset>(
    indices: &mut HybridDecoder<'_>,
    dict: Parts<'_, D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    let mut out = ByteOut::new(offsets, values, n, max_bytes)?;
    let bit_width = indices.bit_width();
    let guaranteed_in_bounds = bit_width < 32 && (1usize << bit_width) <= dict.len();
    let mut block = [0u32; BLOCK];
    let mut taken = 0;
    while taken < n {
        let before = indices.clone();
        let Some(run) = indices.next_run(n - taken)? else {
            return Err(eof(n));
        };

        let mut done = 0;
        match run {
            Run::Rle { value, len } => {
                let (src, l) = dict.value(value)?;
                while done < len && out.push(src, l)? {
                    done += 1;
                }
            }
            Run::BitPacked { data, offset, len } => {
                'blocks: while done < len {
                    let block = &mut block[..(len - done).min(BLOCK)];
                    if guaranteed_in_bounds {
                        // SAFETY: `unpack_stream_uninit` writes an initialized `u32` into every slot.
                        u32::unpack_stream_uninit::<false>(
                            bit_width,
                            data,
                            offset + done,
                            unsafe { as_uninit(block) },
                        );
                    } else {
                        // SAFETY: `unpack_stream_uninit` writes an initialized `u32` into every slot.
                        let max = u32::unpack_stream_uninit::<true>(
                            bit_width,
                            data,
                            offset + done,
                            unsafe { as_uninit(block) },
                        );
                        check_max(max, dict.len())?;
                    }
                    for &i in &*block {
                        // SAFETY: either `guaranteed_in_bounds` (`(1 << bit_width) <= dict.len()`
                        // and `unpack_stream_uninit` masks to `bit_width` bits) or `i <= max < dict.len()`.
                        let (src, l) = unsafe { dict.value_unchecked(i) };
                        if !out.push(src, l)? {
                            break 'blocks;
                        }
                        done += 1;
                    }
                }
            }
        }

        taken += done;
        if done < run.len() {
            // Put back the indices of the run not taken
            *indices = before;
            indices.skip(done)?;
            break;
        }
    }

    Ok(out.finish())
}
