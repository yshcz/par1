use super::utf8_run::*;
use super::*;
use crate::column::value::{Batch, DictEmit};
use crate::selection::WindowSelection;
use arrow_buffer::BooleanBuffer;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::levels::LevelDecoder;

fn frame(out: &mut Vec<u8>, value: &[u8]) {
    out.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
    out.extend_from_slice(value);
}

fn selection(bits: &[bool]) -> WindowSelection {
    let bits: BooleanBuffer = bits.iter().copied().collect();
    WindowSelection::from_boolean_buffer(&bits)
}

type ScanOutput = (usize, usize, Vec<Option<Vec<u8>>>, Batch);

fn scan(
    data: &[u8],
    scan_from: usize,
    keep: &[bool],
    def: Option<&[u8]>,
    validate_utf8: bool,
) -> Result<ScanOutput> {
    let mut levels = LevelDecoder::rle(def.unwrap_or_default(), u8::from(def.is_some())).unwrap();
    let mut pos = scan_from;
    let mut batch = Batch::default();
    let mut emitted = Vec::new();
    let took = select_plain_bytes(
        def.is_some(),
        validate_utf8,
        &mut levels,
        data,
        &mut pos,
        &selection(keep).as_mask_slice().unwrap(),
        &mut BitBufferBuilder::new(64),
        &mut batch,
        |value| {
            emitted.push(value.map(|(_, bytes)| bytes.to_vec()));
            Ok(DictEmit::Continue)
        },
    )?;
    Ok((took, pos, emitted, batch))
}

fn assert_invalid_utf8(error: ParquetError) {
    match error {
        ParquetError::General(s) => assert_eq!(s, "invalid UTF-8 in string column"),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn plain_utf8_runs_match_scalar_for_selected_values() {
    for count in [63, 64, 65, 257] {
        for nullable in [false, true] {
            let keep: Vec<_> = (0..count)
                .map(|i| match i {
                    64 if count == 65 => true,
                    64..=127 => false,
                    128..=191 => !nullable || i % 2 == 0,
                    _ => i % 13 != 4,
                })
                .collect();
            let values: Vec<_> = (0..count)
                .map(|i| {
                    if nullable && (i % 7 == 0 || ((128..192).contains(&i) && keep[i])) {
                        None
                    } else if keep[i] {
                        let len = [0, 12, 13, 127, 128, 255, 256, 32768][i % 8];
                        let mut value = vec![b'x'; len];
                        if len >= 4 {
                            value[..2].copy_from_slice("é".as_bytes());
                            value[len - 2..].copy_from_slice("ß".as_bytes());
                        }
                        Some(value)
                    } else {
                        Some(vec![0xff, 0xc2])
                    }
                })
                .collect();
            let mut data = vec![0xFF; 3];
            let mut def = Vec::new();
            for value in &values {
                def.extend([2, u8::from(value.is_some())]);
                if let Some(value) = value {
                    frame(&mut data, value);
                }
            }
            let expected: Vec<_> = values
                .into_iter()
                .zip(&keep)
                .filter(|(_, keep)| **keep)
                .map(|(value, _)| {
                    value.inspect(|value| assert!(std::str::from_utf8(value).is_ok()))
                })
                .collect();
            let (took, pos, values, mut batch) =
                scan(&data, 3, &keep, nullable.then_some(def.as_slice()), true).unwrap();
            assert_eq!((took, pos), (count, data.len()));
            let (slots, validity) = batch.take_ir();
            assert_eq!(slots, expected.len());
            assert_eq!(values, expected);
            for (i, value) in expected.iter().enumerate() {
                assert_eq!(
                    validity.as_ref().is_none_or(|v| v.mask().is_valid(i)),
                    value.is_some()
                );
            }
        }
    }
}

#[test]
fn plain_utf8_run_boundaries_do_not_heal_invalid_values() {
    for len in [127, 128, 255, 256, 32768] {
        let next = vec![b'x'; len];
        for (values, keep) in [
            (
                [b"\xc2".as_slice(), next.as_slice(), b"ignored".as_slice()],
                [true, true, false],
            ),
            (
                [b"\xc2".as_slice(), b"\x80".as_slice(), next.as_slice()],
                [true, false, true],
            ),
            (
                [next.as_slice(), b"\xff".as_slice(), b"\x80".as_slice()],
                [true, false, true],
            ),
        ] {
            assert!(
                values
                    .iter()
                    .zip(keep)
                    .any(|(v, k)| k && std::str::from_utf8(v).is_err())
            );
            let mut data = Vec::new();
            for value in values {
                frame(&mut data, value);
            }
            let err = scan(&data, 0, &keep, None, true).err().unwrap();
            assert_invalid_utf8(err);
            assert!(scan(&data, 0, &keep, None, false).is_ok());
        }
    }
}

#[test]
fn plain_utf8_run_flushes_before_later_errors() {
    let keep = [true, true, false];
    for (suffix, message) in [
        (
            b"\x01\x00".as_slice(),
            "PLAIN byte array truncated in length prefix",
        ),
        (
            b"\x02\x00\x00\x00x".as_slice(),
            "PLAIN byte array value extends past end of page",
        ),
    ] {
        for value in [b"valid".as_slice(), b"\xff".as_slice()] {
            let mut data = Vec::new();
            frame(&mut data, value);
            data.extend_from_slice(suffix);
            let err = scan(&data, 0, &keep, None, true).err().unwrap();
            if std::str::from_utf8(value).is_ok() {
                assert!(matches!(err, ParquetError::EOF(s) if s == message));
            } else {
                assert_invalid_utf8(err);
            }
        }
    }
    let mut data = Vec::new();
    for _ in 0..64 {
        frame(&mut data, b"\xff");
    }
    let mut keep = vec![true; 66];
    keep[65] = false;
    let def = [2, 1].repeat(64); // the next word runs out of definition levels
    assert_invalid_utf8(scan(&data, 0, &keep, Some(&def), true).err().unwrap());

    let mut levels = LevelDecoder::rle(&[], 0).unwrap();
    let mut calls = 0;
    let err = select_plain_bytes(
        false,
        true,
        &mut levels,
        &data,
        &mut 0,
        &selection(&[true, true, false]).as_mask_slice().unwrap(),
        &mut BitBufferBuilder::new(64),
        &mut Batch::default(),
        |_| {
            calls += 1;
            if calls == 1 {
                Ok(DictEmit::Continue)
            } else {
                Err(ParquetError::General("emit failed".into()))
            }
        },
    )
    .err()
    .unwrap();
    assert_invalid_utf8(err);
}

#[test]
fn plain_utf8_stop_validates_accepted_values_and_rewinds_nullable_input() {
    for first in [b"ok".as_slice(), b"\xff".as_slice()] {
        let mut data = Vec::new();
        frame(&mut data, first);
        let second = data.len();
        frame(&mut data, b"\xc2");
        frame(&mut data, b"last");
        // A selected null has no bytes; the null immediately after Stop
        // is unselected and checks the level position on resume.
        let def = [2, 1, 2, 0, 2, 1, 2, 0, 2, 1];
        let mut levels = LevelDecoder::rle(&def, 1).unwrap();
        let mut scratch = BitBufferBuilder::new(64);
        let mut pos = 0;
        let mut batch = Batch::default();
        let mut offsets = Offsets::<i32>::with_max_bytes(true, first.len());
        let result = select_plain_bytes(
            true,
            true,
            &mut levels,
            &data,
            &mut pos,
            &selection(&[true, true, true, false, true])
                .as_mask_slice()
                .unwrap(),
            &mut scratch,
            &mut batch,
            |value| match value {
                None => offsets.push_null_slot().map(|()| DictEmit::Continue),
                Some((_, bytes)) => offsets.push_strict_value(bytes, first.len(), Utf8Check::Run),
            },
        );
        if first == b"\xff" {
            assert_invalid_utf8(result.unwrap_err());
            continue;
        }
        assert_eq!(result.unwrap(), 2);
        assert_eq!(pos, second);
        let (n, validity) = batch.take_ir();
        assert_eq!(n, 2);
        let validity = validity.unwrap();
        assert!(validity.mask().is_valid(0));
        assert!(!validity.mask().is_valid(1));
        let keep = selection(&[true, false, true]);
        let mask = keep.as_mask_slice().unwrap();
        let mut seen = Vec::new();
        let mut trial_pos = pos;
        let err = select_plain_bytes(
            true,
            true,
            &mut levels.clone(),
            &data,
            &mut trial_pos,
            &mask,
            &mut scratch,
            &mut Batch::default(),
            |value| {
                seen.push(value.map(|(offset, slice)| (offset, slice.to_vec())));
                Ok(DictEmit::Continue)
            },
        )
        .unwrap_err();
        assert_invalid_utf8(err);
        assert_eq!(seen, [Some((second + 4, b"\xc2".to_vec()))]);
        let mut resumed = Vec::new();
        let rows = select_plain_bytes(
            true,
            false,
            &mut levels,
            &data,
            &mut pos,
            &mask,
            &mut scratch,
            &mut batch,
            |value| {
                resumed.push(value.map(|(_, slice)| slice.to_vec()));
                Ok(DictEmit::Continue)
            },
        )
        .unwrap();
        assert_eq!((rows, pos), (3, data.len()));
        assert_eq!(resumed, [Some(b"\xc2".to_vec()), Some(b"last".to_vec())]);
    }
}
