//! Strings read with invalid UTF-8 replaced (`Utf8Mode::Replace`): the
//! values of binary columns with invalid sequences anywhere, in every
//! encoding, read as each string type and string dictionaries, against
//! `String::from_utf8_lossy` of the values read as binary.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, BinaryArray, LargeStringArray, StringArray, StringViewArray};
use arrow_schema::DataType;
use parquet::basic::Encoding;
use rand::prelude::*;

use super::dictionary::assert_unpacks_to;
use super::differential::write_arrow_rs;
use super::generate::Settings;
use super::{ChunkOptions, TestChunk, chunks};
use crate::metadata::Utf8Mode;

/// Pieces of values: ASCII, characters of 2, 3 and 4 bytes, and invalid
/// sequences (a byte that starts nothing, characters cut short, a lone
/// continuation byte, an overlong form, a surrogate, past U+10FFFF).
const PIECES: &[&[u8]] = &[
    b"a",
    b"hello",
    b"a long run of ascii text",
    "é".as_bytes(),
    "漢".as_bytes(),
    "🦀".as_bytes(),
    &[0xFF],
    &[0xC3],
    &[0xE6, 0xBC],
    &[0xF0, 0x9F, 0xA6],
    &[0x80],
    &[0xC0, 0xAF],
    &[0xED, 0xA0, 0x80],
    &[0xF4, 0x90, 0x80, 0x80],
    &[0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE, 0xFE],
];

/// A random value of a few pieces, after one of `prefixes`, so that the
/// values of a `DELTA_BYTE_ARRAY` page share prefixes that end anywhere,
/// inside a character too.
fn value(rng: &mut StdRng, prefixes: &[Vec<u8>], invalid: bool) -> Vec<u8> {
    let mut v = prefixes.choose(rng).cloned().unwrap_or_default();
    let pieces = match invalid {
        true => PIECES,
        false => &PIECES[..6],
    };
    for _ in 0..rng.random_range(0..5) {
        v.extend_from_slice(pieces.choose(rng).unwrap());
    }
    v
}

/// `len` random binary values, null with probability `null_p`, from
/// `distinct` of them (when it is small, a dictionary holds them).
fn values(rng: &mut StdRng, len: usize, null_p: f64, distinct: usize, invalid: bool) -> ArrayRef {
    let mut prefixes: Vec<Vec<u8>> = vec![Vec::new()];
    for _ in 0..4 {
        let p = value(rng, &[Vec::new()], invalid);
        // A prefix cut anywhere, inside a character or an invalid sequence
        let cut = rng.random_range(0..=p.len());
        prefixes.push(p[..cut].to_vec());
    }
    let pool: Vec<Vec<u8>> = (0..distinct)
        .map(|_| value(rng, &prefixes, invalid))
        .collect();
    let mut slots: Vec<Option<Vec<u8>>> = (0..len)
        .map(|_| (!rng.random_bool(null_p)).then(|| pool.choose(rng).unwrap().clone()))
        .collect();
    // Runs of values in order, which share their prefixes
    if rng.random_bool(0.5) {
        slots.sort();
    }
    Arc::new(BinaryArray::from_iter(slots))
}

/// The binary values `raw` as strings of `target`, replaced as
/// `String::from_utf8_lossy` does.
fn lossy(raw: &ArrayRef, target: &DataType) -> ArrayRef {
    let strings: Vec<Option<String>> = raw
        .as_binary::<i32>()
        .iter()
        .map(|v| v.map(|v| String::from_utf8_lossy(v).into_owned()))
        .collect();
    match target {
        DataType::Utf8 => Arc::new(StringArray::from(strings)),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from(strings)),
        _ => Arc::new(StringViewArray::from(strings)),
    }
}

fn replace() -> ChunkOptions {
    ChunkOptions {
        utf8: Utf8Mode::Replace,
        ..ChunkOptions::default()
    }
}

/// Reads `chunk` as `target` with replacement, in random reads and skips,
/// against the rows of `want` (strings of the value type of a dictionary).
fn compare_replaced(chunk: &TestChunk, target: &DataType, want: &ArrayRef, rng: &mut StdRng) {
    let mut r = chunk
        .reader_with(chunk.data.clone(), target, &replace())
        .unwrap();
    let max = *[1, 3, 40, 300, 5000].choose(rng).unwrap();
    let mut row = 0;
    while row < chunk.rows {
        let n = rng.random_range(0..=max);
        if rng.random_bool(0.2) {
            row += r.skip(n).unwrap();
            continue;
        }
        let got = r
            .read(n)
            .unwrap_or_else(|e| panic!("{target} at {row}: {e}"));
        assert!(!got.is_empty() || n == 0 || row == chunk.rows);
        got.to_data()
            .validate_full()
            .unwrap_or_else(|e| panic!("{target} at {row}: {e}"));
        let expect = want.slice(row, got.len());
        match target {
            DataType::Dictionary(_, _) => assert_unpacks_to(&got, &expect, &(target, row)),
            _ => {
                assert_eq!(got.data_type(), target);
                assert_eq!(got.len(), n.min(chunk.rows - row));
                if got.as_ref() != expect.as_ref() {
                    panic!("{target} at {row}\n got {got:?}\nwant {expect:?}");
                }
            }
        }
        row += got.len();
    }
}

fn dict(key: DataType, value: DataType) -> DataType {
    DataType::Dictionary(Box::new(key), Box::new(value))
}

#[test]
fn invalid_utf8_is_replaced_in_every_encoding() {
    let mut rng = StdRng::seed_from_u64(40);
    let targets = [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        dict(DataType::Int32, DataType::Utf8),
        dict(DataType::Int16, DataType::Utf8View),
        dict(DataType::UInt32, DataType::LargeUtf8),
    ];
    let encodings = [
        None,
        Some(Encoding::PLAIN),
        Some(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        Some(Encoding::DELTA_BYTE_ARRAY),
    ];
    let mut replaced = 0;
    for round in 0..64 {
        let invalid = round % 8 != 0;
        let len = *[1, 30, 400, 1200].choose(&mut rng).unwrap();
        let null_p = *[0.0, 0.2, 0.9].choose(&mut rng).unwrap();
        let distinct = *[1, 5, 60, 2000].choose(&mut rng).unwrap();
        let array = values(&mut rng, len, null_p, distinct, invalid);
        let encoding = encodings[round % encodings.len()];
        let settings = Settings {
            dictionary: encoding.is_none() || rng.random_bool(0.5),
            dictionary_page_size: *[64, 1 << 20].choose(&mut rng).unwrap(),
            encoding,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&array, &settings, &mut rng);
        for chunk in chunks(&file) {
            // The values as stored
            let raw = chunk
                .reader(&DataType::Binary)
                .unwrap()
                .read(chunk.rows)
                .unwrap();
            let valid = raw
                .as_binary::<i32>()
                .iter()
                .flatten()
                .all(|v| std::str::from_utf8(v).is_ok());
            replaced += usize::from(!valid);
            for target in &targets {
                let value = match target {
                    DataType::Dictionary(_, v) => v.as_ref(),
                    t => t,
                };
                let want = lossy(&raw, value);
                compare_replaced(&chunk, target, &want, &mut rng);
                // Strict: an error exactly when a value is invalid
                let mut strict = chunk.reader(target).unwrap();
                let ok = (0..chunk.rows).try_fold(0, |row, _| match row < chunk.rows {
                    true => strict.read(chunk.rows).map(|a| row + a.len()),
                    false => Ok(row),
                });
                assert_eq!(ok.is_ok(), valid, "{target} {settings:?}");
            }
        }
    }
    assert!(replaced > 20, "{replaced}");
}

#[test]
fn replaced_values_grow_past_views_and_prefixes() {
    // Values of DELTA_BYTE_ARRAY pages that are valid only with their
    // prefix, invalid only because of it, and short values whose
    // replacement makes them longer than a view inlines
    let cases: Vec<Vec<&[u8]>> = vec![
        vec![
            b"x\xE6",
            b"x\xE6\xBC\xA2",
            b"x\xE6\xBC\xA2\xE6\xBC",
            b"x\xE6\xBC\xA2ok",
        ],
        vec![
            b"\xFFabc",
            b"\xFFabcdef",
            b"\xFFabcdefghijklmnop",
            b"\xFFab",
        ],
        vec![
            b"\xFF\xFF\xFF\xFF\xFF",
            b"\xFF\xFF\xFF\xFF\xFF\xFF",
            b"ok",
            b"\xC3",
        ],
        vec![
            b"a valid prefix longer than twelve \xF0\x9F",
            b"a valid prefix longer than twelve \xF0\x9F\xA6\x80",
            b"a valid prefix longer than twelve \xF0\x9F\xA6",
            b"a valid prefix longer than twelve ",
        ],
    ];
    let mut rng = StdRng::seed_from_u64(41);
    for values in cases {
        let array: ArrayRef = Arc::new(BinaryArray::from_iter_values(
            values.iter().cycle().take(40),
        ));
        for encoding in [
            Encoding::PLAIN,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ] {
            for v2 in [false, true] {
                let settings = Settings {
                    v2,
                    dictionary: false,
                    encoding: Some(encoding),
                    page_rows: *[1, 3, 7, 100].choose(&mut rng).unwrap(),
                    write_batch: 1,
                    required: true,
                    ..Settings::random(&mut rng)
                };
                let file = write_arrow_rs(&array, &settings, &mut rng);
                for chunk in chunks(&file) {
                    let raw = chunk
                        .reader(&DataType::Binary)
                        .unwrap()
                        .read(chunk.rows)
                        .unwrap();
                    for target in [DataType::Utf8, DataType::Utf8View, DataType::LargeUtf8] {
                        let want = lossy(&raw, &target);
                        for _ in 0..4 {
                            compare_replaced(&chunk, &target, &want, &mut rng);
                        }
                    }
                }
            }
        }
    }
}

/// Replaced values count against the byte budget of a batch once replaced:
/// a batch ends early where the next value would pass it, as in strict mode,
/// and holds at least one value, whatever the encoding and the string type.
#[test]
fn replaced_values_end_a_batch_at_its_budget() {
    use super::lossy_limited_reader;
    const BUDGET: usize = 100;
    // 10 invalid bytes make 30, 40 make 120 (past the budget alone)
    let pool: [&[u8]; 5] = [&[0xFF; 10], b"a valid value", &[0xC3], &[0x80; 40], b"x"];
    let array: ArrayRef = Arc::new(BinaryArray::from_iter_values(
        (0..90).map(|i| pool[(i * 7 + i / 5) % pool.len()]),
    ));
    let mut rng = StdRng::seed_from_u64(42);
    for encoding in [
        Encoding::PLAIN,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
    ] {
        let settings = Settings {
            dictionary: false,
            encoding: Some(encoding),
            page_rows: 1000,
            required: true,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&array, &settings, &mut rng);
        for chunk in chunks(&file) {
            let raw = chunk
                .reader(&DataType::Binary)
                .unwrap()
                .read(chunk.rows)
                .unwrap();
            let raw = raw.as_binary::<i32>();
            for target in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
                let want = lossy(&(Arc::new(raw.clone()) as ArrayRef), &target);
                // The bytes a value takes of the budget: all of them for
                // offsets, those of a value copied to the built values for
                // views (replaced, or built from a DELTA_BYTE_ARRAY page)
                let cost = |i: usize| {
                    let (stored, len) = (raw.value(i), want_len(&want, i));
                    let copied = std::str::from_utf8(stored).is_err()
                        || encoding == Encoding::DELTA_BYTE_ARRAY;
                    match target {
                        DataType::Utf8View if len <= 12 || !copied => 0,
                        _ => len,
                    }
                };
                let mut r = lossy_limited_reader(&chunk, &target, BUDGET);
                let mut row = 0;
                let mut short = 0;
                while row < chunk.rows {
                    let got = r.read(1000).unwrap();
                    assert!(!got.is_empty());
                    got.to_data().validate_full().unwrap();
                    let expect = want.slice(row, got.len());
                    assert_eq!(
                        got.as_ref(),
                        expect.as_ref(),
                        "{target} {encoding} at {row}"
                    );
                    let used: usize = (row..row + got.len()).map(cost).sum();
                    assert!(
                        used <= BUDGET || got.len() == 1,
                        "{target} {encoding}: {used}"
                    );
                    let end = row + got.len();
                    if end < chunk.rows {
                        assert!(used + cost(end) > BUDGET, "{target} {encoding} ends early");
                        short += 1;
                    }
                    row = end;
                }
                assert!(short > 5, "{target} {encoding}: {short}");
            }
        }
    }
}

/// The length of value `i` of the strings `a`.
fn want_len(a: &ArrayRef, i: usize) -> usize {
    match a.data_type() {
        DataType::Utf8 => a.as_string::<i32>().value(i).len(),
        DataType::LargeUtf8 => a.as_string::<i64>().value(i).len(),
        _ => a.as_string_view().value(i).len(),
    }
}
