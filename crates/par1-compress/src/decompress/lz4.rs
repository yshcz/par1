//! `LZ4_RAW` and deprecated `LZ4` (Hadoop framing, LZ4 frames, raw block)
//! decompression, plus resumable raw-block streaming into uninitialized memory.

use std::mem::MaybeUninit;

use super::{Dst, take, take_array};

/// Reads the length-extension bytes following a nibble of `15` in an LZ4
/// sequence token, adding them to `base`.
#[inline(always)]
fn read_ext(src: &[u8], r: &mut usize, mut base: usize) -> Result<usize, String> {
    loop {
        let &byte = src
            .get(*r)
            .ok_or_else(|| "truncated LZ4 length extension".to_string())?;
        *r += 1;
        base = base
            .checked_add(usize::from(byte))
            .ok_or_else(|| "LZ4 length overflow".to_string())?;
        if byte != 0xFF {
            return Ok(base);
        }
    }
}

pub(super) fn decompress_lz4_raw(input: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let written = lz4_flex::block::decompress_into(input, dst).map_err(|e| e.to_string())?;
    if written != dst.len() {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

/// Resumable, zero-zero-fill raw LZ4 block decompressor writing directly into
/// uninitialized memory.
pub(super) fn fill_lz4_raw(
    src: &[u8],
    r: &mut usize,
    w: &mut usize,
    dst: &mut [MaybeUninit<u8>],
    target: usize,
) -> Result<(), String> {
    let total = dst.len();
    let target = target.min(total);

    while (*w < target || (*w == total && *r < src.len())) && *r < src.len() {
        let token = src[*r];
        *r += 1;

        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_ext(src, r, lit_len)?;
        }

        let lit_end_r = r
            .checked_add(lit_len)
            .filter(|&e| e <= src.len())
            .ok_or_else(|| format!("a literal of {lit_len} bytes past the end"))?;
        let lit_end_w = w
            .checked_add(lit_len)
            .filter(|&e| e <= total)
            .ok_or_else(|| format!("a literal of {lit_len} bytes past the output"))?;
        if lit_len > 0 {
            // SAFETY: `src[*r..lit_end_r]` and `dst[*w..lit_end_w]` are both
            // `lit_len` bytes long and non-overlapping.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().add(*r),
                    dst.as_mut_ptr().add(*w).cast::<u8>(),
                    lit_len,
                );
            }
            *r = lit_end_r;
            *w = lit_end_w;
        }

        // The last sequence of an LZ4 block has literals only.
        if *r == src.len() {
            if *w != total {
                return Err(format!("decompresses to {} bytes", *w));
            }
            return Ok(());
        }

        let off_bytes = src
            .get(*r..*r + 2)
            .ok_or_else(|| "truncated LZ4 match offset".to_string())?;
        *r += 2;
        let offset = usize::from(u16::from_le_bytes([off_bytes[0], off_bytes[1]]));
        if offset == 0 || offset > *w {
            return Err(format!("a copy from {offset} bytes back at byte {}", *w));
        }

        let mut match_len = usize::from(token & 0xF) + 4;
        if token & 0xF == 0xF {
            match_len = read_ext(src, r, match_len)?;
        }
        if *r == src.len() {
            return Err("the block ends with a match".to_string());
        }

        let match_end_w = w
            .checked_add(match_len)
            .filter(|&e| e <= total)
            .ok_or_else(|| format!("a match of {match_len} bytes past the output"))?;

        let start = *w - offset;
        if offset >= match_len {
            dst.copy_within(start..start + match_len, *w);
        } else if offset == 1 {
            let val = dst[*w - 1];
            dst[*w..match_end_w].fill(val);
        } else {
            // Seed one period of `offset` bytes, then double via `copy_within`.
            dst.copy_within(start..*w, *w);
            let mut copied = offset;
            while copied < match_len {
                let step = copied.min(match_len - copied);
                dst.copy_within(*w..*w + step, *w + copied);
                copied += step;
            }
        }
        *w = match_end_w;
    }

    if *r == src.len() && *w != total {
        return Err(format!("decompresses to {} bytes", *w));
    }
    Ok(())
}

/// The deprecated `LZ4` codec: Hadoop framing, else LZ4 frames, else a raw
/// block. Each variant is decompressed only if the sizes it records, read
/// without output, add up to the page, so the page is zero-filled only for
/// a claim that some variant backs.
pub(super) fn decompress_lz4(input: &[u8], dst: &mut Dst<'_>) -> Result<(), String> {
    let len = dst.len();
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => match decompress_lz4_hadoop(input, dst.init_to(len)) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        },
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        let decoded = lz4_frames_len(input)
            .and_then(|n| holds(n, len, "the frames"))
            .and_then(|()| decompress_lz4_frames(input, dst.init_to(len)));
        match decoded {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .and_then(|()| decompress_lz4_raw(input, dst.init_to(len)))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

/// Checks that some variant of the deprecated `LZ4` codec that
/// [`decompress_lz4`] tries records sizes that hold `len` bytes.
pub(super) fn check_lz4_len(input: &[u8], len: usize) -> Result<(), String> {
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        match lz4_frames_len(input).and_then(|n| holds(n, len, "the frames")) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

fn holds(n: usize, len: usize, what: &str) -> Result<(), String> {
    if n != len {
        return Err(format!("{what} hold {n} bytes"));
    }

    Ok(())
}

/// The length a raw LZ4 block decompresses to, read from its sequences
/// without decompressing it. It fails where `lz4_flex` fails for want of
/// bytes; match offsets are left to `lz4_flex`.
pub(super) fn lz4_block_len(input: &[u8]) -> Result<usize, String> {
    let mut r = 0usize;
    let mut len = 0usize;
    loop {
        let &token = input
            .get(r)
            .ok_or_else(|| format!("1 bytes expected, {} left", input.len() - r))?;
        r += 1;

        let mut literals = usize::from(token >> 4);
        if literals == 15 {
            literals = read_ext(input, &mut r, literals)?;
        }

        let lit_end = r
            .checked_add(literals)
            .filter(|&e| e <= input.len())
            .ok_or_else(|| format!("{literals} bytes expected, {} left", input.len() - r))?;
        r = lit_end;
        len = len.saturating_add(literals);

        // The last sequence has literals only.
        if r == input.len() {
            return Ok(len);
        }

        if input.len() - r < 2 {
            return Err(format!("2 bytes expected, {} left", input.len() - r));
        }
        r += 2;
        let mut matched = usize::from(token & 0xF) + 4;
        if token & 0xF == 0xF {
            matched = read_ext(input, &mut r, matched)?;
        }

        len = len.saturating_add(matched);
        if r == input.len() {
            return Err("the block ends with a match".to_string());
        }
    }
}

fn be_u32(input: &mut &[u8]) -> Result<usize, String> {
    Ok(u32::from_be_bytes(take_array(input)?) as usize)
}

/// Splits one Hadoop chunk off `input`: its compressed bytes.
fn hadoop_chunk<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let compressed = be_u32(input)?;
    take(input, compressed).map_err(|_| format!("a chunk of {compressed} bytes is truncated"))
}

/// Checks that the Hadoop framing of `input` holds exactly `len` bytes,
/// without decompressing it: as blocks of one chunk each, by their
/// uncompressed lengths, else as blocks of several chunks, whose lengths
/// are read from their sequences.
fn check_lz4_hadoop(input: &[u8], len: usize) -> Result<(), String> {
    let mut rest = input;
    let mut total = 0usize;
    let one_chunk_each = loop {
        if rest.is_empty() {
            break true;
        }

        let Ok(block_len) = be_u32(&mut rest) else {
            break false;
        };
        if hadoop_chunk(&mut rest).is_err() {
            break false;
        }

        total = total.saturating_add(block_len);
    };

    if one_chunk_each && total == len {
        return Ok(());
    }

    let mut rest = input;
    let mut total = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let mut left = block_len;
        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let n = if chunk.is_empty() {
                0
            } else {
                lz4_block_len(chunk)?
            };

            left = left
                .checked_sub(n)
                .ok_or_else(|| format!("a block of {block_len} bytes has more in its chunks"))?;
            if left == 0 {
                break;
            }

            if n == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }

        total = total.saturating_add(block_len);
        if total > len {
            return Err(format!("the blocks hold at least {total} bytes"));
        }
    }

    holds(total, len, "the blocks")
}

/// Called after [`check_lz4_hadoop`].
fn decompress_lz4_hadoop(input: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let mut rest = input;
    let mut pos = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let end = pos
            .checked_add(block_len)
            .filter(|&end| end <= dst.len())
            .ok_or("the blocks hold more than the page")?;

        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let out = dst.get_mut(pos..end).ok_or("a chunk overran its block")?;

            // Hadoop writes an empty input as an empty chunk, which
            // `lz4_flex` rejects.
            let written = if chunk.is_empty() {
                0
            } else {
                lz4_flex::block::decompress_into(chunk, out).map_err(|e| e.to_string())?
            };

            pos += written.min(out.len());
            if pos == end {
                break;
            }

            if written == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }
    }

    holds(pos, dst.len(), "the blocks")
}

const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;

/// The magic of skippable frames, whose low 4 bits are free.
const LZ4_SKIPPABLE_MAGIC: u32 = 0x184D_2A50;

/// The window of linked LZ4 blocks.
const LZ4_WINDOW: usize = 64 << 10;

fn is_lz4_frame(input: &[u8]) -> bool {
    input
        .first_chunk::<4>()
        .map(|magic| u32::from_le_bytes(*magic))
        .is_some_and(|magic| magic == LZ4_FRAME_MAGIC || magic & !0xF == LZ4_SKIPPABLE_MAGIC)
}

/// The descriptor of an LZ4 frame.
struct Lz4Frame {
    linked: bool,
    block_max: usize,
    content_size: Option<u64>,
}

/// What [`walk_lz4_frames`] finds, in order.
enum Lz4Item<'a> {
    Frame(Lz4Frame),
    /// A block, stored uncompressed or not.
    Block {
        data: &'a [u8],
        stored: bool,
    },
    /// The end of a frame, with its content checksum if it has one.
    End(Option<u32>),
}

/// Walks a sequence of LZ4 frames (the format of `lz4 -c`), skippable ones
/// included, checking the header checksums and, with `verify_blocks`, the
/// block checksums (xxHash32 of the stored block).
fn walk_lz4_frames<'a>(
    mut input: &'a [u8],
    verify_blocks: bool,
    mut visit: impl FnMut(Lz4Item<'a>) -> Result<(), String>,
) -> Result<(), String> {
    let u32_le = |b: [u8; 4]| u32::from_le_bytes(b);

    while !input.is_empty() {
        let magic = u32_le(take_array(&mut input)?);
        if magic & !0xF == LZ4_SKIPPABLE_MAGIC {
            let size = u32_le(take_array(&mut input)?) as usize;
            take(&mut input, size)?;
            continue;
        }

        if magic != LZ4_FRAME_MAGIC {
            return Err(format!("unknown frame magic {magic:#010x}"));
        }

        let descriptor = input;
        let [flags, block_descriptor] = take_array(&mut input)?;
        if flags >> 6 != 1 || flags & 0x02 != 0 || block_descriptor & 0x8F != 0 {
            return Err(format!(
                "unsupported frame descriptor {flags:#04x} {block_descriptor:#04x}"
            ));
        }

        let block_max = match (block_descriptor >> 4) & 7 {
            4 => 64 << 10,
            5 => 256 << 10,
            6 => 1 << 20,
            7 => 4 << 20,
            code => return Err(format!("invalid block maximum size code {code}")),
        };

        if flags & 0x01 != 0 {
            return Err("the frame needs a dictionary".to_string());
        }

        let content_size = if flags & 0x08 != 0 {
            Some(u64::from_le_bytes(take_array(&mut input)?))
        } else {
            None
        };

        let descriptor = &descriptor[..descriptor.len() - input.len()];
        let [header_checksum] = take_array(&mut input)?;
        if (xxh32(descriptor, 0) >> 8) as u8 != header_checksum {
            return Err("frame header checksum mismatch".to_string());
        }

        let block_checksums = flags & 0x10 != 0;
        let content_checksum = flags & 0x04 != 0;
        visit(Lz4Item::Frame(Lz4Frame {
            linked: flags & 0x20 == 0,
            block_max,
            content_size,
        }))?;

        loop {
            let word = u32_le(take_array(&mut input)?);
            if word == 0 {
                break;
            }

            let size = (word & 0x7FFF_FFFF) as usize;
            if size > block_max {
                return Err(format!(
                    "a block of {size} bytes exceeds the frame's maximum of {block_max}"
                ));
            }

            let data = take(&mut input, size)?;
            if block_checksums {
                let checksum = u32_le(take_array(&mut input)?);
                if verify_blocks && xxh32(data, 0) != checksum {
                    return Err("block checksum mismatch".to_string());
                }
            }

            visit(Lz4Item::Block {
                data,
                stored: word & 0x8000_0000 != 0,
            })?;
        }

        let checksum = if content_checksum {
            Some(u32_le(take_array(&mut input)?))
        } else {
            None
        };

        visit(Lz4Item::End(checksum))?;
    }

    Ok(())
}

/// The length a sequence of LZ4 frames decompresses to, read from the
/// lengths of their blocks' sequences and checked against the content sizes
/// they record, with their header and block checksums verified.
fn lz4_frames_len(input: &[u8]) -> Result<usize, String> {
    let mut total = 0usize;
    let mut frame_len = 0usize;
    let mut frame = None;
    walk_lz4_frames(input, true, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_len = 0;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let block_max = frame.as_ref().map_or(0, |f| f.block_max);
                let n = if stored {
                    data.len()
                } else {
                    lz4_block_len(data)?
                };
                if n > block_max {
                    return Err(format!(
                        "a block of {n} bytes exceeds the frame's maximum of {block_max}"
                    ));
                }

                frame_len = frame_len.saturating_add(n);
            }
            Lz4Item::End(_) => {
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != frame_len as u64
                {
                    return Err(format!("a frame of {size} bytes holds {frame_len}"));
                }

                total = total.saturating_add(frame_len);
            }
        }

        Ok(())
    })?;

    Ok(total)
}

/// Called after [`lz4_frames_len`] (which verifies the block checksums);
/// verifies the content checksums.
fn decompress_lz4_frames(input: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let mut pos = 0;
    let mut frame_start = 0;
    let mut frame = None;

    walk_lz4_frames(input, false, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_start = pos;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let (linked, block_max) = frame
                    .as_ref()
                    .map_or((false, 0), |f| (f.linked, f.block_max));
                let (before, after) = dst.split_at_mut(pos);
                let limit = after.len().min(block_max);
                let out = &mut after[..limit];
                let written = if stored {
                    out.get_mut(..data.len())
                        .ok_or("the frames hold more than the page")?
                        .copy_from_slice(data);
                    data.len()
                } else if linked {
                    let dict = &before[pos.saturating_sub(LZ4_WINDOW).max(frame_start)..];
                    lz4_flex::block::decompress_into_with_dict(data, out, dict)
                        .map_err(|e| e.to_string())?
                } else {
                    lz4_flex::block::decompress_into(data, out).map_err(|e| e.to_string())?
                };

                pos = pos
                    .checked_add(written)
                    .filter(|&end| end <= dst.len())
                    .ok_or("lz4_flex reported more than it was given")?;
            }
            Lz4Item::End(checksum) => {
                let content = &dst[frame_start..pos];
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != content.len() as u64
                {
                    return Err(format!(
                        "a frame of {size} bytes decompresses to {}",
                        content.len()
                    ));
                }

                if checksum.is_some_and(|checksum| xxh32(content, 0) != checksum) {
                    return Err("content checksum mismatch".to_string());
                }
            }
        }

        Ok(())
    })?;

    holds(pos, dst.len(), "the frames")
}

/// xxHash32 of `input`, the checksum of LZ4 frames.
pub(super) fn xxh32(input: &[u8], seed: u32) -> u32 {
    const P1: u32 = 0x9E37_79B1;
    const P2: u32 = 0x85EB_CA77;
    const P3: u32 = 0xC2B2_AE3D;
    const P4: u32 = 0x27D4_EB2F;
    const P5: u32 = 0x1656_67B1;

    let round = |acc: u32, lane: &[u8; 4]| {
        acc.wrapping_add(u32::from_le_bytes(*lane).wrapping_mul(P2))
            .rotate_left(13)
            .wrapping_mul(P1)
    };

    let (stripes, tail) = input.as_chunks::<16>();
    let mut h = if stripes.is_empty() {
        seed.wrapping_add(P5)
    } else {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        for stripe in stripes {
            let (lanes, _) = stripe.as_chunks::<4>();
            for (v, lane) in v.iter_mut().zip(lanes) {
                *v = round(*v, lane);
            }
        }

        let [v1, v2, v3, v4] = v;
        v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18))
    };

    // The length is added modulo 2^32.
    h = h.wrapping_add(input.len() as u32);

    let (words, bytes) = tail.as_chunks::<4>();
    for word in words {
        h = h
            .wrapping_add(u32::from_le_bytes(*word).wrapping_mul(P3))
            .rotate_left(17)
            .wrapping_mul(P4);
    }

    for &byte in bytes {
        h = h
            .wrapping_add(u32::from(byte).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }

    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^ (h >> 16)
}
