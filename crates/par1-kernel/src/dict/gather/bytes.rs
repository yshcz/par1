//! Byte-array offset dictionary adapters and byte-copying dictionary gather kernels.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::column::Scalar;

use crate::bitpack::{BitPackedSlice, Lane, unpack_stream, unpack_stream_max};
use crate::buffers::{InitCursor, offset_room, reserve};
pub use crate::byte_sink::OffsetDictionary;
use crate::byte_sink::{ByteOut, FixedWidthDictSink, OffsetSink, ViewDictionary};
use crate::rle::{BoundHybrid, Checkpoint, NarrowSink, Run};

use super::{BLOCK, check_indices, check_max, decode_dict_fixed, eof};

impl<O: Offset + Scalar> OffsetDictionary<O> {
    /// The same dictionary as views into its values buffer, the only buffer
    /// of the result, or an error if a value of more than 12 bytes starts past
    /// `u32::MAX`.
    pub fn to_views(&self) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        reserve(&mut views, self.len())?;
        let values = self.values();
        for w in self.offsets().windows(2) {
            let (start, end) = (w[0].as_usize(), w[1].as_usize());
            let v = &values[start..end];
            let view = if v.len() <= 12 {
                let mut b = [0u8; 16];
                b[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());
                b[4..4 + v.len()].copy_from_slice(v);
                u128::from_le_bytes(b)
            } else {
                let (Ok(at), Ok(len)) = (u32::try_from(start), u32::try_from(v.len())) else {
                    return Err(ParquetError::general_fmt(format_args!(
                        "dictionary value at {start} past the u32 offsets of views"
                    )));
                };
                let head = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                u128::from(len) | (u128::from(head) << 32) | (u128::from(at) << 96)
            };
            views.push(view);
        }
        let bufs = vec![self.values_buf()];
        if self.is_utf8() {
            ViewDictionary::try_new_utf8(views, bufs)
        } else {
            ViewDictionary::try_new(views, bufs)
        }
    }
}

impl OffsetDictionary<i32> {
    /// Decodes `n` PLAIN byte-array dictionary entries from `data` directly
    /// into a validated [`OffsetDictionary<i32>`] in a single pass.
    pub fn from_plain(data: &[u8], n: usize, utf8: bool) -> Result<Self> {
        crate::plain::decode_bytes::decode_offset_dictionary(data, n, utf8)
    }
}

/// The offsets and values of an [`OffsetDictionary`].
#[derive(Clone, Copy)]
pub(super) struct Parts<'a, O> {
    offsets: &'a [O],
    values: &'a [u8],
}

impl<O: Offset + Scalar> Parts<'_, O> {
    pub(super) fn from_dict(dict: &OffsetDictionary<O>) -> Parts<'_, O> {
        Parts {
            offsets: dict.offsets(),
            values: dict.values(),
        }
    }

    fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline(always)]
    fn value_at(&self, i: u32) -> (&[u8], usize) {
        let i = i as usize;
        let start = self.offsets[i].as_usize();
        let end = self.offsets[i + 1].as_usize();
        (&self.values[start..], end - start)
    }

    #[inline(always)]
    fn value(&self, i: u32) -> Result<(&[u8], usize)> {
        check_max(i, self.len())?;
        Ok(self.value_at(i))
    }
}

/// Appends the values of `dict` that the indices of `indices` select to an
/// offsets buffer and a values buffer, copying their bytes, as many as fit.
pub fn gather_bytes<D: Offset + Scalar, O: Offset>(
    dict: &OffsetDictionary<D>,
    indices: &[u32],
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    check_indices(indices, dict.len())?;
    let dict = Parts::from_dict(dict);
    let mut out = ByteOut::new(offsets, values, indices.len(), max_bytes)?;
    for &i in indices {
        let (src, len) = dict.value_at(i);
        if !out.push(src, len)? {
            break;
        }
    }
    Ok(out.finish())
}

fn decode_equal_width<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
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
    let start = dict.offsets()[0].as_usize();
    let bytes = &dict.values()[start..start + dict.len() * width];
    decode_dict_fixed(indices, bytes, width, n, values)?;
    if had == 0 {
        offsets.push(O::usize_as(base));
    }
    offsets.extend((1..=n).map(|k| O::usize_as(base + k * width)));
    Ok(Some(n))
}

/// Appends the values of `dict` that the next `n` indices of `indices` select
/// to an offsets buffer and a values buffer, as many as fit.
pub fn decode_dict_bytes<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    if let Some(width) = dict.width()
        && let Some(taken) =
            decode_equal_width(indices, dict, width, n, max_bytes, offsets, values)?
    {
        return Ok(taken);
    }
    let dict = Parts::from_dict(dict);
    #[cfg(target_arch = "x86_64")]
    if crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
        return unsafe { gather_dict_bytes_avx2(indices, dict, n, max_bytes, offsets, values) };
    }
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) fn gather_dict_bytes_avx2<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: Parts<'_, D>,
    n: usize,
    max_bytes: usize,
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<usize> {
    gather_dict_bytes(indices, dict, n, max_bytes, offsets, values)
}

#[inline(always)]
pub(super) fn gather_dict_bytes<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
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
        let stopped = indices.checkpoint(|indices| {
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
                            unpack_stream(bit_width, data, offset + done, block);
                        } else {
                            let max = unpack_stream_max(bit_width, data, offset + done, block);
                            check_max(max, dict.len())?;
                        }
                        for &i in &*block {
                            let (src, l) = dict.value_at(i);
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
                Ok(Checkpoint::Rewind {
                    advance: done,
                    value: true,
                })
            } else {
                Ok(Checkpoint::Keep(false))
            }
        })?;
        if stopped {
            break;
        }
    }

    Ok(out.finish())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn gather_dict_bytes_into_avx2<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    sink: &mut OffsetSink<O>,
) -> Result<usize> {
    gather_dict_bytes_into_with(indices, dict, n, max_bytes, sink)
}

struct GatherDictOp<'i, 'a> {
    indices: &'i mut BoundHybrid<'a>,
    n: usize,
}

struct GatherDictStep<'b, 't, 'r, 'a, 'd, D: Offset + Scalar, O: Offset> {
    bit_width: u8,
    block: &'b mut [u32; BLOCK],
    n: usize,
    taken: &'t mut usize,
    batch: &'r mut crate::byte_sink::DictByteOut<'a, 'd, D, O>,
}

impl<D: Offset + Scalar, O: Offset> crate::rle::HybridCheckpointOp<bool>
    for GatherDictStep<'_, '_, '_, '_, '_, D, O>
{
    #[inline(always)]
    fn run(self, indices: &mut BoundHybrid<'_>) -> Result<Checkpoint<bool>> {
        let Some(run) = indices.next_run(self.n - *self.taken)? else {
            return Err(eof(self.n));
        };
        let mut done = 0;
        match run {
            Run::Rle { value, len } => {
                done = self.batch.push_repeated(value, len)?;
            }
            Run::BitPacked { data, offset, len } => {
                while done < len {
                    let step = (len - done).min(BLOCK);
                    let keys = &mut self.block[..step];
                    unpack_stream(self.bit_width, data, offset + done, keys);
                    let pushed = self.batch.push_keys(keys)?;
                    done += pushed;
                    if pushed < step {
                        break;
                    }
                }
            }
        }
        *self.taken += done;
        if done < run.len() {
            Ok(Checkpoint::Rewind {
                advance: done,
                value: true,
            })
        } else {
            Ok(Checkpoint::Keep(false))
        }
    }
}

impl<'d, D: Offset + Scalar, O: Offset> crate::byte_sink::DictOutOp<'d, D, O>
    for GatherDictOp<'_, '_>
{
    type Output = ();

    #[inline(always)]
    fn run(self, batch: &mut crate::byte_sink::DictByteOut<'_, 'd, D, O>) -> Result<()> {
        let bit_width = self.indices.bit_width();
        let mut block = [0u32; BLOCK];
        let mut taken = 0;
        while taken < self.n {
            let stopped = self.indices.checkpoint_op(GatherDictStep {
                bit_width,
                block: &mut block,
                n: self.n,
                taken: &mut taken,
                batch,
            })?;
            if stopped {
                break;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn gather_dict_bytes_into_with<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    sink: &mut OffsetSink<O>,
) -> Result<usize> {
    let ((), taken) = sink.with_dict_out(dict, n, max_bytes, GatherDictOp { indices, n })?;
    Ok(taken)
}

struct FixedWidthNarrowSink<'a, 'b, 'd, O: Offset, const W: usize, const N: usize> {
    out: &'a mut FixedWidthDictSink<'b, 'd, O>,
}

impl<O: Offset, const W: usize, const N: usize> NarrowSink<'_>
    for FixedWidthNarrowSink<'_, '_, '_, O, W, N>
{
    #[inline(always)]
    fn rle(&mut self, value: u32, len: usize) -> Result<()> {
        self.out.push_rle(value, len)
    }

    #[inline(always)]
    fn packed_aligned(&mut self, data: BitPackedSlice<'_>, len: usize) -> Result<()> {
        self.out.push_narrow::<W, N>(data, 0, len)
    }

    #[inline(never)]
    fn packed(&mut self, data: BitPackedSlice<'_>, offset: usize, len: usize) -> Result<()> {
        self.out.push_narrow::<W, N>(data, offset, len)
    }
}

fn decode_equal_width_into<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    sink: &mut OffsetSink<O>,
) -> Result<Option<usize>> {
    sink.with_fixed_width_dict(dict, n, max_bytes, |out, width| {
        let bit_width = indices.bit_width();
        let use_narrow = (1..=8).contains(&bit_width) && (width >= 4 || !out.has_lut());
        if use_narrow {
            macro_rules! run_w {
                ($w:literal, $n:literal) => {{
                    let mut narrow = FixedWidthNarrowSink::<O, $w, $n> { out };
                    if !indices.drive_narrow_runs::<$w>(n, &mut narrow)? {
                        return Err(eof(n));
                    }
                }};
            }
            match bit_width {
                1 => run_w!(1, 2),
                2 => run_w!(2, 4),
                3 => run_w!(3, 8),
                4 => run_w!(4, 16),
                5 => run_w!(5, 32),
                6 => run_w!(6, 64),
                7 => run_w!(7, 128),
                8 => run_w!(8, 256),
                _ => unreachable!(),
            }
        } else {
            let mut block = [const { MaybeUninit::<u32>::uninit() }; BLOCK];
            let complete = indices.for_each_run(n, |run| {
                let k = run.len();
                match run {
                    Run::Rle { value, .. } => out.push_rle(value, k),
                    Run::BitPacked { data, offset, .. } => {
                        let mut done = 0;
                        while done < k {
                            let step = (k - done).min(BLOCK);
                            let mut cursor = InitCursor::new(&mut block[..step]);
                            let _ = u32::unpack_stream_cursor::<false>(
                                bit_width,
                                data,
                                offset + done,
                                &mut cursor,
                                step,
                            );
                            out.push_keys(cursor.into_init_exact())?;
                            done += step;
                        }
                        Ok(())
                    }
                }
            })?;
            if !complete {
                return Err(eof(n));
            }
        }
        Ok(())
    })
}

#[inline(never)]
fn gather_dict_bytes_into_portable<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    sink: &mut OffsetSink<O>,
) -> Result<usize> {
    gather_dict_bytes_into_with(indices, dict, n, max_bytes, sink)
}

/// Appends the values of `dict` selected by the next `n` indices of `indices`
/// directly into a sealed [`OffsetSink`], stopping cleanly at `max_bytes` or
/// `O::MAX_OFFSET` and leaving unused indices in `indices`.
pub fn decode_dict_bytes_into<D: Offset + Scalar, O: Offset>(
    indices: &mut BoundHybrid<'_>,
    dict: &OffsetDictionary<D>,
    n: usize,
    max_bytes: usize,
    sink: &mut OffsetSink<O>,
) -> Result<usize> {
    if let Some(taken) = decode_equal_width_into(indices, dict, n, max_bytes, sink)? {
        return Ok(taken);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
        return unsafe { gather_dict_bytes_into_avx2(indices, dict, n, max_bytes, sink) };
    }
    gather_dict_bytes_into_portable(indices, dict, n, max_bytes, sink)
}
