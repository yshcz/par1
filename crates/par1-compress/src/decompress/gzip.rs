//! `GZIP` one-shot decompression across concatenated RFC 1952 members.

use super::{Dst, take, take_array};

/// Whether `flate2`'s inflate writes into uninitialised memory as it is.
/// With miniz_oxide as the backend (`flate2-rust_backend` alone),
/// `decompress_uninit` zero-fills all the output space of every call, the
/// rest of the page once per gzip member; zlib-rs, which `flate2-zlib-rs`
/// selects over miniz_oxide, does not.
pub(super) const INFLATE_UNINIT: bool = cfg!(feature = "flate2-zlib-rs");

/// Splits the header of a gzip member (RFC 1952) off `input`.
fn gzip_header(input: &mut &[u8]) -> Result<(), String> {
    const FHCRC: u8 = 0x02;
    const FEXTRA: u8 = 0x04;
    const FNAME: u8 = 0x08;
    const FCOMMENT: u8 = 0x10;
    const RESERVED: u8 = 0xE0;

    let whole = *input;
    let [id1, id2, method, flags, ..] = take_array::<10>(input)?;
    if [id1, id2, method] != [0x1f, 0x8b, 8] {
        return Err("not a gzip member".to_string());
    }

    if flags & RESERVED != 0 {
        return Err(format!("reserved gzip flags {flags:#04x}"));
    }

    if flags & FEXTRA != 0 {
        let len = u16::from_le_bytes(take_array(input)?);
        take(input, usize::from(len))?;
    }

    for flag in [FNAME, FCOMMENT] {
        if flags & flag != 0 {
            let end = input
                .iter()
                .position(|&b| b == 0)
                .ok_or("unterminated gzip header string")?;
            take(input, end + 1)?;
        }
    }

    if flags & FHCRC != 0 {
        let header_len = whole.len() - input.len();
        let expected = u16::from_le_bytes(take_array(input)?);
        let mut crc = flate2::Crc::new();
        crc.update(&whole[..header_len]);
        if crc.sum() as u16 != expected {
            return Err("gzip header CRC mismatch".to_string());
        }
    }

    Ok(())
}

/// Decompresses one or more concatenated gzip members: into the
/// uninitialised page with `uninit`, else into the page zero-filled once.
pub(super) fn decompress_gzip(
    inflate: &mut flate2::Decompress,
    mut input: &[u8],
    dst: &mut Dst<'_>,
    uninit: bool,
) -> Result<(), String> {
    use flate2::{FlushDecompress, Status};

    let len = dst.len();
    let mut written = 0;
    loop {
        gzip_header(&mut input)?;
        inflate.reset(false);
        let member_start = written;

        loop {
            let (in_before, out_before) = (inflate.total_in(), inflate.total_out());
            let room = len - written;
            let status = if uninit {
                let out = &mut dst.uninit_mut()[written..];
                inflate.decompress_uninit(input, out, FlushDecompress::None)
            } else {
                let out = &mut dst.init_to(len)[written..];
                inflate.decompress(input, out, FlushDecompress::None)
            }
            .map_err(|e| format!("invalid deflate stream: {e}"))?;
            let consumed = inflate.total_in() - in_before;
            let produced = inflate.total_out() - out_before;
            if produced > room as u64 || consumed > input.len() as u64 {
                return Err("inflate reported more than it was given".to_string());
            }

            written += produced as usize;

            if uninit {
                // SAFETY: [local] inflate wrote `produced` bytes after the old
                // `written`, and all preceding bytes were already initialized.
                #[expect(
                    unsafe_code,
                    reason = "flate2::Decompress::decompress_uninit reports initialized byte count out-of-band"
                )]
                unsafe {
                    dst.assume_init(written);
                }
            }

            input = &input[consumed as usize..];

            if status == Status::StreamEnd {
                break;
            }

            if consumed == 0 && produced == 0 {
                return Err(if written == len {
                    "decompresses to more than the page".to_string()
                } else {
                    format!("truncated deflate stream after {written} bytes")
                });
            }
        }

        let [c0, c1, c2, c3, s0, s1, s2, s3] =
            take_array(&mut input).map_err(|_| "truncated gzip trailer".to_string())?;
        let member = &dst.init_to(written)[member_start..];
        let mut crc = flate2::Crc::new();
        crc.update(member);
        if crc.sum() != u32::from_le_bytes([c0, c1, c2, c3]) {
            return Err("gzip CRC-32 mismatch".to_string());
        }

        if u32::from_le_bytes([s0, s1, s2, s3]) != member.len() as u32 {
            return Err("gzip length mismatch".to_string());
        }

        if input.is_empty() {
            break;
        }
    }

    if written != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}
