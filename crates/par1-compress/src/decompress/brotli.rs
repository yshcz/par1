//! `BROTLI` one-shot decompression with progressive window growth so
//! unbacked claims do not trigger upfront allocation or zero-fill.

use super::Dst;
#[cfg(test)]
use super::tests;

/// The output space zero-filled before the Brotli decoder first needs more.
const BROTLI_FIRST_WINDOW: usize = 64 << 10;

/// Why a decompression into a growing `Vec` failed.
pub(super) enum Grow {
    /// The `Vec` could not grow by this many bytes.
    Reserve(usize, std::collections::TryReserveError),
    /// The stream is corrupt.
    Stream(String),
}

enum BrotliDst<'a, 'b> {
    Vec { out: &'a mut Vec<u8>, start: usize },
    Dst(&'a mut Dst<'b>),
}

impl BrotliDst<'_, '_> {
    fn prepare(&mut self, window: usize) -> Result<&mut [u8], Grow> {
        match self {
            Self::Vec { out, start } => {
                let more = (*start + window).saturating_sub(out.len());
                out.try_reserve_exact(more)
                    .map_err(|e| Grow::Reserve(more, e))?;
                #[cfg(test)]
                tests::count_zeroed(more);
                out.resize(*start + window, 0);
                Ok(&mut out[*start..])
            }
            Self::Dst(dst) => Ok(dst.init_to(window)),
        }
    }
}

#[inline(never)]
fn decompress_brotli_into(
    input: &[u8],
    len: usize,
    target: &mut BrotliDst<'_, '_>,
) -> Result<(), Grow> {
    use brotli::enc::StandardAlloc;
    use brotli::{BrotliDecompressStream, BrotliResult, BrotliState};

    let mut state = BrotliState::new_strict(
        StandardAlloc::default(),
        StandardAlloc::default(),
        StandardAlloc::default(),
    );

    // The output space doubles as the decoder fills it, so a claim the
    // stream does not back is not zero-filled.
    let mut window = len.min(input.len().saturating_mul(4).max(BROTLI_FIRST_WINDOW));
    let mut available_in = input.len();
    let mut input_offset = 0;
    let mut output_offset = 0;
    let mut total_out = 0;
    loop {
        let dst = target.prepare(window)?;
        let mut available_out = dst.len() - output_offset;
        match BrotliDecompressStream(
            &mut available_in,
            &mut input_offset,
            input,
            &mut available_out,
            &mut output_offset,
            dst,
            &mut total_out,
            &mut state,
        ) {
            BrotliResult::ResultSuccess => break,
            BrotliResult::NeedsMoreOutput if window < len => {
                window = window.saturating_mul(2).min(len);
            }
            BrotliResult::NeedsMoreOutput => {
                return Err(Grow::Stream(
                    "decompresses to more than the page".to_string(),
                ));
            }
            BrotliResult::NeedsMoreInput => {
                return Err(Grow::Stream(format!(
                    "truncated brotli stream after {output_offset} bytes"
                )));
            }
            BrotliResult::ResultFailure => {
                return Err(Grow::Stream("invalid brotli stream".to_string()));
            }
        }
    }

    if available_in != 0 {
        return Err(Grow::Stream(format!(
            "{available_in} bytes follow the end of the brotli stream"
        )));
    }

    if output_offset != len {
        return Err(Grow::Stream(format!(
            "decompresses to {output_offset} bytes"
        )));
    }

    Ok(())
}

/// [`decompress_brotli`] appending to `out`, which grows as the decoder
/// fills it, doubling up to `len`: a claim the stream does not back is not
/// allocated. On an error `out` may hold more bytes than it did.
pub(super) fn decompress_brotli_vec(
    input: &[u8],
    len: usize,
    out: &mut Vec<u8>,
) -> Result<(), Grow> {
    let start = out.len();
    decompress_brotli_into(input, len, &mut BrotliDst::Vec { out, start })
}

pub(super) fn decompress_brotli(input: &[u8], dst: &mut Dst<'_>) -> Result<(), String> {
    let len = dst.len();
    decompress_brotli_into(input, len, &mut BrotliDst::Dst(dst)).map_err(|err| match err {
        Grow::Stream(msg) => msg,
        Grow::Reserve(_, e) => e.to_string(),
    })
}
