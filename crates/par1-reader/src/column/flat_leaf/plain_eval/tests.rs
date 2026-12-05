use par1_format::errors::Result;
use par1_ir::Bitmap;
use par1_ir::bitmap::BitBufferBuilder;

use super::super::super::bytes::plain_source::SliceSource;
use super::scan::walk_plain;
use super::sink::plain_view;

fn page(values: &[Option<&[u8]>]) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    let mut valid = vec![0u8; values.len().div_ceil(8)];
    for (i, v) in values.iter().enumerate() {
        if let Some(v) = v {
            valid[i / 8] |= 1 << (i % 8);
            data.extend_from_slice(&(v.len() as u32).to_le_bytes());
            data.extend_from_slice(v);
        }
    }
    (data, valid)
}

fn bits(mask: &Bitmap) -> Vec<bool> {
    (0..mask.len()).map(|i| mask.mask().is_valid(i)).collect()
}

fn empty_bits(
    data: &[u8],
    rows: usize,
    valid: Option<&[u8]>,
    want_empty: bool,
    null_allowed: bool,
    utf8: bool,
) -> Result<(usize, Vec<bool>)> {
    let mut out = BitBufferBuilder::new(0);
    let mut source = SliceSource::new(data);
    let end = walk_plain(&mut source, 0, rows, valid, utf8, &mut out, |_, value| {
        Ok(value.map_or(null_allowed, |(_, len)| (len == 0) == want_empty))
    })?;
    Ok((end, bits(&out.finish_bitmap())))
}

#[test]
fn walk_matches_lengths_nulls_and_blocks() {
    let long = [b'x'; 200];
    let mut values: Vec<Option<&[u8]>> = Vec::new();
    for i in 0..300usize {
        values.push(match i % 11 {
            0 => None,
            1 => Some(b"abc"),
            2 => Some(&long),
            3 => Some("é".as_bytes()),
            _ => Some(b""),
        });
    }
    for nullable in [false, true] {
        let values: Vec<_> = values
            .iter()
            .map(|v| if nullable { *v } else { Some(v.unwrap_or(b"")) })
            .collect();
        let (data, valid) = page(&values);
        let valid = nullable.then_some(valid.as_slice());
        for want_empty in [false, true] {
            for null_allowed in [false, true] {
                let (end, got) =
                    empty_bits(&data, values.len(), valid, want_empty, null_allowed, true).unwrap();
                assert_eq!(end, data.len());
                let expected: Vec<bool> = values
                    .iter()
                    .map(|v| v.map_or(null_allowed, |v| v.is_empty() == want_empty))
                    .collect();
                assert_eq!(got, expected);
            }
        }
    }
}

#[test]
fn walk_checks_utf8_and_framing() {
    // An invalid byte in a value, and a character split across two
    // values whose length prefixes hold a high byte, are both errors.
    let bad: [&[u8]; 2] = [b"ok", &[0xE2, 0x82]];
    let (data, _) = page(&bad.map(Some));
    assert!(empty_bits(&data, 2, None, false, false, true).is_err());
    assert!(empty_bits(&data, 2, None, false, false, false).is_ok());

    let mut head = vec![b'a'; 126];
    head.extend([0xE2, 0x82]);
    let mut tail = vec![0xACu8];
    tail.extend([b'a'; 127]);
    let (data, _) = page(&[Some(&head), Some(&tail)]);
    assert!(empty_bits(&data, 2, None, false, false, true).is_err());

    let (data, _) = page(&[Some(b"abcd")]);
    assert!(empty_bits(&data[..6], 1, None, false, false, true).is_err());
    assert!(empty_bits(&data[..3], 1, None, false, false, true).is_err());
}

#[test]
fn plain_view_matches_view_of() {
    use par1_kernel::plain::decode_bytes::view_of;
    let bytes: Vec<u8> = (0..40u8).map(|b| b.wrapping_mul(37)).collect();
    for len in 0..=20usize {
        let (data, _) = page(&[Some(&bytes[..len])]);
        // With and without bytes after the value to load past.
        for data in [data.clone(), [data.as_slice(), &[0xFF; 16]].concat()] {
            let got = plain_view(&data, 4, len, 3, 4);
            assert_eq!(got, view_of(&bytes[..len], 3, 4), "len {len}");
        }
    }
}
