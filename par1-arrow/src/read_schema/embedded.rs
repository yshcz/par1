//! Decoding the Arrow schema a writer embeds under
//! [`ARROW_SCHEMA_META_KEY`](crate::schema::ARROW_SCHEMA_META_KEY).

use arrow_schema::Schema;
use par1_format::errors::{ParquetError, Result};

fn general(message: String) -> ParquetError {
    ParquetError::General(message)
}

/// Decodes the value of an `ARROW:schema` key-value pair: base64 (standard
/// alphabet; padding optional) of an IPC `Schema` message, after either a
/// continuation marker (`FF FF FF FF`) and a little-endian `u32` length, or
/// the length alone (the format before Arrow 0.15), or nothing.
///
/// The value comes from a file: errors on invalid base64, a message that is
/// not a valid flatbuffer `Schema` message, and a schema Arrow rejects.
pub fn decode_arrow_schema(value: &str) -> Result<Schema> {
    let bytes = base64_decode(value)?;
    let message = match bytes.as_slice() {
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
    let message = arrow_ipc::root_as_message(message).map_err(|e| {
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
