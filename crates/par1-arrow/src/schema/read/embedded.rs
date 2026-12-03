//! Decoding the Arrow schema a writer embeds under
//! [`ARROW_SCHEMA_META_KEY`](crate::schema::ARROW_SCHEMA_META_KEY).
//!
//! Decoding an IPC message needs the `ipc` feature (enabled by default).

use arrow_schema::Schema;
#[cfg(feature = "ipc")]
use flatbuffers::VerifierOptions;
use par1_format::errors::{ParquetError, Result};

#[cfg(feature = "ipc")]
use super::MAX_NESTING_DEPTH;

fn general(message: String) -> ParquetError {
    ParquetError::General(message)
}

/// The most bytes the flatbuffer verifier may visit per byte of the
/// message.
///
/// Flatbuffers lets any number of offsets point at the same table or
/// string, and the conversion to an Arrow schema allocates a field and its
/// name for every visit, so a few kilobytes that share their tables could
/// expand to gigabytes. The verifier counts every byte it visits, once per
/// visit (the apparent size: each table's offset, vtable and the vtable
/// entries of its fields, scalars, vectors and strings without their
/// terminators). A message that shares nothing visits each table once:
/// schemas written by arrow-rs visit at most 1.85 times their bytes
/// (measured over wide and deep schemas of every shape), and by count a
/// writer that packs the smallest fields as tightly as the format allows,
/// all sharing one vtable, under 3 times.
#[cfg(feature = "ipc")]
const APPARENT_SIZE_PER_BYTE: usize = 8;

/// The fewest bytes of the message per table it visits. A table starts with
/// a 4-byte aligned offset to its vtable, so a message that shares nothing
/// has at most one table per 4 bytes (arrow-rs writes one per 19 or more).
#[cfg(feature = "ipc")]
const BYTES_PER_TABLE: usize = 4;

/// The deepest nesting of flatbuffer tables. A Parquet schema within
/// [`MAX_NESTING_DEPTH`] maps to Arrow fields nested at most
/// `2 * MAX_NESTING_DEPTH + 1` deep (a repeated group is a list of
/// structs), below the message and the schema tables and above the type of
/// a leaf, its dictionary encoding and the dictionary's index type (or a
/// metadata pair).
#[cfg(feature = "ipc")]
const MAX_TABLE_DEPTH: usize = 2 * MAX_NESTING_DEPTH + 8;

/// The verifier limits for a message of `len` bytes: work in proportion to
/// the bytes present, and the depth an embedded schema of a convertible
/// Parquet schema can have.
#[cfg(feature = "ipc")]
fn verifier_options(len: usize) -> VerifierOptions {
    VerifierOptions {
        max_depth: MAX_TABLE_DEPTH,
        max_tables: len / BYTES_PER_TABLE,
        max_apparent_size: len.saturating_mul(APPARENT_SIZE_PER_BYTE),
        ..VerifierOptions::default()
    }
}

/// Decodes the value of an `ARROW:schema` key-value pair: base64 (standard
/// alphabet; padding optional) of an IPC `Schema` message, after either a
/// continuation marker (`FF FF FF FF`) and a little-endian `u32` length, or
/// the length alone (the format before Arrow 0.15), or nothing.
///
/// The value comes from a file: errors on invalid base64, a message that is
/// not a valid flatbuffer `Schema` message, and a schema Arrow rejects. The
/// work and memory are in proportion to the length of `value`: errors on a
/// message whose tables are nested deeper than an Arrow schema of a
/// convertible Parquet schema can be, or that would expand beyond a small
/// multiple of its size (tables or strings shared by several offsets, which
/// no writer of Arrow schemas produces).
///
/// Decoding needs the `ipc` feature (enabled by default). Without it,
/// every input, including malformed base64, returns a feature error
/// without attempting to decode the value.
pub fn decode_arrow_schema(value: &str) -> Result<Schema> {
    #[cfg(feature = "ipc")]
    {
        let bytes = base64_decode(value)?;
        decode_ipc_schema(&bytes)
    }
    #[cfg(not(feature = "ipc"))]
    {
        let _ = value;
        Err(general(
            "The embedded Arrow schema needs the `ipc` feature".to_string(),
        ))
    }
}

/// Decodes the IPC `Schema` message `bytes`.
#[cfg(feature = "ipc")]
fn decode_ipc_schema(bytes: &[u8]) -> Result<Schema> {
    let message = match bytes {
        [0xFF, 0xFF, 0xFF, 0xFF, a, b, c, d, rest @ ..]
            if u32::from_le_bytes([*a, *b, *c, *d]) as usize <= rest.len() =>
        {
            rest
        }
        [a, b, c, d, rest @ ..] if u32::from_le_bytes([*a, *b, *c, *d]) as usize == rest.len() => {
            rest
        }
        all => all,
    };
    let options = verifier_options(message.len());
    let message = arrow_ipc::root_as_message_with_opts(&options, message).map_err(|e| {
        general(format!(
            "The embedded Arrow schema is not an IPC message: {e}"
        ))
    })?;
    let schema = message
        .header_as_schema()
        .ok_or_else(|| general("The embedded Arrow schema is not a Schema message".to_string()))?;
    arrow_ipc::convert::try_fb_to_schema(schema)
        .map_err(|e| general(format!("The embedded Arrow schema is invalid: {e}")))
}

/// Decodes base64 of the standard alphabet (RFC 4648), with or without `=`
/// padding.
#[cfg(any(feature = "ipc", test))]
pub(super) fn base64_decode(text: &str) -> Result<Vec<u8>> {
    let text = text.as_bytes();
    let text = text
        .strip_suffix(b"==")
        .or_else(|| text.strip_suffix(b"="))
        .unwrap_or(text);
    if text.len() % 4 == 1 {
        return Err(general(format!(
            "The embedded Arrow schema is not base64: {} symbols",
            text.len()
        )));
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    let (chunks, rest) = text.as_chunks::<4>();
    let sextets = |chunk: &[u8]| -> Result<u32> {
        chunk.iter().try_fold(0u32, |acc, &symbol| {
            let value = match symbol {
                b'A'..=b'Z' => symbol - b'A',
                b'a'..=b'z' => symbol - b'a' + 26,
                b'0'..=b'9' => symbol - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => {
                    return Err(general(format!(
                        "The embedded Arrow schema is not base64: byte {symbol:#04x}"
                    )));
                }
            };
            Ok((acc << 6) | u32::from(value))
        })
    };
    for chunk in chunks {
        let triple = sextets(chunk)?;
        out.extend_from_slice(&triple.to_be_bytes()[1..]);
    }
    if !rest.is_empty() {
        // 2 or 3 symbols: 1 or 2 bytes, left-aligned in 12 or 18 bits.
        let bits = sextets(rest)? << (6 * (4 - rest.len()));
        let bytes = bits.to_be_bytes();
        out.extend_from_slice(&bytes[1..rest.len()]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_rfc_4648() {
        for (expected, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
            ("foob", "Zm9vYg"),
            ("fooba", "Zm9vYmE"),
        ] {
            assert_eq!(base64_decode(encoded).unwrap(), expected.as_bytes());
        }
        let all: Vec<u8> = (0..=255).collect();
        let encoded = crate::schema::base64_encode(&all);
        assert_eq!(base64_decode(&encoded).unwrap(), all);
        for bad in ["Z", "Zm9vY", "Zm9v!", "Zm=v", "====", "Zg==="] {
            assert!(base64_decode(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn garbage_is_an_error() {
        for value in [
            "",
            "AAAA",
            "/////wAAAAA=",
            "////",
            "QUJDRA==",
            "zzzzzzzzzzzz",
        ] {
            assert!(decode_arrow_schema(value).is_err(), "{value}");
        }
    }
}
