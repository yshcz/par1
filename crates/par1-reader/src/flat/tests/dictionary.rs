//! Columns read as Arrow dictionaries: against the arrow-rs reader where it
//! reads the same dictionary, against the column read without the
//! dictionary otherwise, with fallback pages, every key type, key
//! overflow, and hostile dictionary pages.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::{Array, ArrayRef, DictionaryArray, PrimitiveArray, make_array};
use arrow_data::transform::MutableArrayData;
use arrow_schema::DataType;
use bytes::Bytes;
use par1_format::types::{CompressionCodec, Encoding, Type as PhysicalType};
use rand::prelude::*;

use super::differential::write_arrow_rs;
use super::generate::{Settings, array, arrow_rs_types};
use super::hostile::{column, dictionary, int32s, meta, plain_v1, reader, rle_run, v1_levels};
use super::{ChunkOptions, TestChunk, chunks, drain, reference};

/// The key types of Arrow dictionaries.
const KEYS: [DataType; 8] = [
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::UInt8,
    DataType::UInt16,
    DataType::UInt32,
    DataType::UInt64,
];

fn dict_type(key: &DataType, value: &DataType) -> DataType {
    DataType::Dictionary(Box::new(key.clone()), Box::new(value.clone()))
}

/// The values of the dictionary array `a`, slot by slot: a null key is a
/// null slot.
pub(crate) fn unpack(a: &ArrayRef) -> ArrayRef {
    let a = a.as_any_dictionary();
    if a.values().is_empty() {
        return arrow_array::new_null_array(a.values().data_type(), a.keys().len());
    }
    let values = a.values().to_data();
    let keys = a.normalized_keys();
    let mut out = MutableArrayData::new(vec![&values], true, keys.len());
    for (i, &k) in keys.iter().enumerate() {
        match a.keys().is_valid(i) {
            true => out.try_extend(0, k, k + 1).unwrap(),
            false => out.try_extend_nulls(1).unwrap(),
        }
    }
    make_array(out.freeze())
}

/// Asserts that the dictionary array `got` holds the values of `want`.
pub(crate) fn assert_unpacks_to(got: &ArrayRef, want: &ArrayRef, context: &dyn std::fmt::Debug) {
    let DataType::Dictionary(_, value) = got.data_type() else {
        panic!("{} is not a dictionary: {context:?}", got.data_type());
    };
    assert_eq!(value.as_ref(), want.data_type(), "{context:?}");
    assert_eq!(got.len(), want.len(), "{context:?}");
    if want.data_type() == &DataType::Null {
        assert_eq!(got.logical_null_count(), got.len());
        return;
    }
    // The keys within the values, and the values valid for their type
    got.to_data()
        .validate_full()
        .unwrap_or_else(|e| panic!("{context:?}: {e}"));
    let values = unpack(got);
    if values.as_ref() != want.as_ref() {
        panic!("{context:?}\n got {values:?}\nwant {want:?}");
    }
    // Every value of the dictionary is valid, and a batch without nulls
    // has no validity
    let dict = got.as_any_dictionary();
    assert_eq!(dict.values().null_count(), 0, "{context:?}");
    if got.null_count() == 0 {
        assert!(got.nulls().is_none(), "{context:?}");
    }
}

/// Reads `chunk` as `target`, a dictionary, with random reads and skips,
/// and compares each read with the rows of `want` (not a dictionary) from
/// `at`; a read returns at least one row while there are rows left.
/// Returns the rows compared.
fn compare_dictionary(
    chunk: &TestChunk,
    target: &DataType,
    want: &ArrayRef,
    at: usize,
    rng: &mut StdRng,
    options: &ChunkOptions,
) -> usize {
    let mut reader = chunk
        .reader_with(chunk.data.clone(), target, options)
        .unwrap();
    let max = *[3, 40, 300, 5000].choose(rng).unwrap();
    let mut row = 0;
    let mut compared = 0;
    while row < chunk.rows {
        let left = chunk.rows - row;
        let n = rng.random_range(0..=max);
        if rng.random_bool(0.3) {
            assert_eq!(reader.skip(n).unwrap(), n.min(left));
            row += n.min(left);
            continue;
        }
        let got = reader
            .read(n)
            .unwrap_or_else(|e| panic!("read {n} at {row} as {target}: {e}"));
        assert!((n.min(1)..=n.min(left)).contains(&got.len()), "{n} {row}");
        assert_eq!(got.data_type(), target);
        assert_unpacks_to(&got, &want.slice(at + row, got.len()), &(target, row));
        row += got.len();
        compared += got.len();
    }
    assert_eq!(reader.read(10).unwrap().len(), 0);
    compared
}

/// A random array of `data_type` whose distinct values fit keys of 8 bits.
fn random_array(rng: &mut StdRng, data_type: &DataType) -> ArrayRef {
    let len = *[1, 20, 400, 1500].choose(rng).unwrap();
    let null_p = *[0.0, 0.0, 0.05, 0.5, 0.95, 1.0].choose(rng).unwrap();
    let distinct = *[1, 3, 40, 100].choose(rng).unwrap();
    array(rng, data_type, len, null_p, distinct)
}

#[test]
fn every_type_as_a_dictionary_of_every_key() {
    let mut rng = StdRng::seed_from_u64(30);
    for data_type in arrow_rs_types() {
        let mut compared = 0;
        for round in 0..8 {
            let key = &KEYS[round % KEYS.len()];
            let array = random_array(&mut rng, &data_type);
            let settings = Settings::random(&mut rng);
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let want = reference(&file);
            let target = dict_type(key, &data_type);
            let mut at = 0;
            for chunk in chunks(&file) {
                compared += compare_dictionary(
                    &chunk,
                    &target,
                    &want,
                    at,
                    &mut rng,
                    &ChunkOptions::default(),
                );
                at += chunk.rows;
            }
        }
        assert!(compared > 200, "{data_type}: {compared} rows compared");
    }
}

/// `values` as a dictionary array of keys `K`, `len` slots drawn at random,
/// null with probability `null_p`.
fn dictionary_array<K: ArrowDictionaryKeyType>(
    rng: &mut StdRng,
    values: ArrayRef,
    len: usize,
    null_p: f64,
) -> ArrayRef {
    use arrow_buffer::ArrowNativeType;
    let n = values.len();
    let keys: PrimitiveArray<K> = (0..len)
        .map(|_| {
            (!rng.random_bool(null_p))
                .then(|| K::Native::from_usize(rng.random_range(0..n)).unwrap())
        })
        .collect();
    Arc::new(DictionaryArray::<K>::try_new(keys, values).unwrap())
}

fn random_dictionary(rng: &mut StdRng, key: &DataType, value: &DataType) -> ArrayRef {
    let len = *[20, 400, 1500].choose(rng).unwrap();
    let null_p = *[0.0, 0.1, 0.9].choose(rng).unwrap();
    let distinct = *[1, 7, 100].choose(rng).unwrap();
    let values = array(rng, value, distinct, 0.0, distinct);
    match key {
        DataType::Int8 => dictionary_array::<Int8Type>(rng, values, len, null_p),
        DataType::Int16 => dictionary_array::<Int16Type>(rng, values, len, null_p),
        DataType::Int32 => dictionary_array::<Int32Type>(rng, values, len, null_p),
        DataType::Int64 => dictionary_array::<Int64Type>(rng, values, len, null_p),
        DataType::UInt8 => dictionary_array::<UInt8Type>(rng, values, len, null_p),
        DataType::UInt16 => dictionary_array::<UInt16Type>(rng, values, len, null_p),
        DataType::UInt32 => dictionary_array::<UInt32Type>(rng, values, len, null_p),
        _ => dictionary_array::<UInt64Type>(rng, values, len, null_p),
    }
}

#[test]
fn dictionary_columns_match_arrow_rs() {
    // The value types arrow-rs reads as a dictionary: those of INT32,
    // INT64, FLOAT and DOUBLE, and byte arrays
    let values = [
        DataType::Int8,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt16,
        DataType::UInt64,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, Some("UTC".into())),
        DataType::Decimal32(7, 2),
        DataType::Decimal64(15, 3),
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView,
        DataType::FixedSizeBinary(5),
    ];
    let mut rng = StdRng::seed_from_u64(31);
    for value in &values {
        for (round, key) in KEYS.iter().enumerate() {
            let array = random_dictionary(&mut rng, key, value);
            let settings = Settings {
                dictionary: round % 4 != 0,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let want = reference(&file);
            assert_eq!(want.data_type(), array.data_type(), "{settings:?}");
            let target = want.data_type().clone();
            let plain = unpack(&want);
            let mut at = 0;
            for chunk in chunks(&file) {
                // Batches the size of arrow-rs's, compared as they are
                let mut r = chunk.reader(&target).unwrap();
                let mut row = 0;
                while row < chunk.rows {
                    let got = r.read(chunk.rows).unwrap();
                    assert!(!got.is_empty());
                    let expect = want.slice(at + row, got.len());
                    assert_eq!(got.as_ref(), expect.as_ref(), "{target} {settings:?}");
                    row += got.len();
                }
                compare_dictionary(
                    &chunk,
                    &target,
                    &plain,
                    at,
                    &mut rng,
                    &ChunkOptions::default(),
                );
                at += chunk.rows;
            }
        }
    }
}

#[test]
fn dictionary_pages_share_their_values_and_fallback_cuts_batches() {
    let mut rng = StdRng::seed_from_u64(32);
    for data_type in [DataType::Utf8, DataType::Int64, DataType::Utf8View] {
        for v2 in [false, true] {
            let array = array(&mut rng, &data_type, 3000, 0.1, 3000);
            let settings = Settings {
                v2,
                dictionary: true,
                dictionary_page_size: 4096,
                data_page_size: 512,
                page_rows: 100,
                write_batch: 16,
                row_group_rows: 1 << 20,
                encoding: None,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let want = reference(&file);
            let chunk = &chunks(&file)[0];
            let target = dict_type(&DataType::Int32, &data_type);
            let mut r = chunk.reader(&target).unwrap();
            let mut row = 0;
            let mut dictionaries: Vec<ArrayRef> = Vec::new();
            let mut short = 0;
            while row < chunk.rows {
                let got = r.read(30).unwrap();
                assert_unpacks_to(&got, &want.slice(row, got.len()), &row);
                if got.len() < 30 && row + got.len() < chunk.rows {
                    short += 1;
                }
                dictionaries.push(Arc::clone(got.as_any_dictionary().values()));
                row += got.len();
            }
            // The batches of the dictionary pages share one array of values;
            // the first batch of PLAIN pages ends the dictionary ones
            let first = &dictionaries[0];
            let shared = dictionaries
                .iter()
                .take_while(|d| Arc::ptr_eq(d, first))
                .count();
            assert!(shared >= 2, "{shared}");
            assert!(short >= 1);
            assert!(
                !dictionaries
                    .iter()
                    .skip(shared)
                    .any(|d| Arc::ptr_eq(d, first))
            );
        }
    }
}

#[test]
fn keys_that_do_not_fit() {
    let mut rng = StdRng::seed_from_u64(33);
    for data_type in [
        DataType::Int32,
        DataType::Utf8,
        DataType::FixedSizeBinary(4),
    ] {
        for dictionary in [true, false] {
            // 300 distinct values, each over 3 rows in a row
            let pool: ArrayRef = match &data_type {
                DataType::Int32 => Arc::new(arrow_array::Int32Array::from_iter_values(0..300)),
                DataType::Utf8 => Arc::new(arrow_array::StringArray::from_iter_values(
                    (0..300).map(|i| format!("value {i}")),
                )),
                _ => Arc::new(
                    arrow_array::FixedSizeBinaryArray::try_from_iter(
                        (0..300u32).map(|i| i.to_le_bytes()),
                    )
                    .unwrap(),
                ),
            };
            let data = pool.to_data();
            let mut m = MutableArrayData::new(vec![&data], false, 900);
            for i in 0..900 {
                m.try_extend(0, i / 3, i / 3 + 1).unwrap();
            }
            let values = make_array(m.freeze());
            let settings = Settings {
                dictionary,
                dictionary_page_size: 1 << 20,
                page_rows: 20_000,
                data_page_size: 1 << 20,
                row_group_rows: 1 << 20,
                required: true,
                encoding: None,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&values, &settings, &mut rng);
            let want = reference(&file);
            let chunk = &chunks(&file)[0];
            for key in [DataType::Int8, DataType::UInt8] {
                let target = dict_type(&key, &data_type);
                // All 300 in one batch: an error, never wrapped keys
                let mut r = chunk.reader(&target).unwrap();
                let e = r.read(900).unwrap_err().to_string();
                assert!(e.contains("overflow the keys"), "{e}");
                assert!(r.read(1).is_err());

                // Batches of 100 rows hold 34 distinct values at most
                let mut r = chunk.reader(&target).unwrap();
                let mut row = 0;
                while row < 900 {
                    let got = r.read(100).unwrap();
                    assert_unpacks_to(&got, &want.slice(row, got.len()), &(&target, row));
                    assert!(got.as_any_dictionary().values().len() <= 35);
                    row += got.len();
                }
            }
            // Keys of 16 bits hold them all
            let target = dict_type(&DataType::Int16, &data_type);
            let got = chunk.reader(&target).unwrap().read(900).unwrap();
            assert_unpacks_to(&got, &want, &target);
        }
    }
}

#[test]
fn dictionary_targets_with_nulls_and_offsets() {
    // Reads that start and end anywhere: every batch size from a few
    // offsets, with nulls in runs and scattered
    let mut rng = StdRng::seed_from_u64(34);
    for data_type in [
        DataType::Utf8,
        DataType::Int16,
        DataType::Boolean,
        DataType::Decimal128(30, 2),
    ] {
        for null_p in [0.0, 0.3, 1.0] {
            let array = array(&mut rng, &data_type, 500, null_p, 20);
            let settings = Settings {
                page_rows: 37,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&array, &settings, &mut rng);
            let want = reference(&file);
            let target = dict_type(&DataType::UInt16, &data_type);
            let mut at = 0;
            for chunk in chunks(&file) {
                for (offset, batch) in [(0, 1), (3, 7), (99, 64), (250, 1000)] {
                    let mut r = chunk.reader(&target).unwrap();
                    let skipped = r.skip(offset).unwrap();
                    let mut row = skipped;
                    while row < chunk.rows {
                        let got = r.read(batch).unwrap();
                        assert_unpacks_to(&got, &want.slice(at + row, got.len()), &(offset, batch));
                        row += got.len();
                    }
                }
                at += chunk.rows;
            }
        }
    }
}

/// The body of a v1 page of 4 optional slots, all valid, whose indices are
/// two RLE runs of 2: `a` and `b`.
fn indices_page(a: u8, b: u8) -> Vec<u8> {
    let mut body = v1_levels(&rle_run(4, 1));
    body.push(4);
    body.extend(rle_run(2, a));
    body.extend(rle_run(2, b));
    plain_v1(4, Encoding::RLE_DICTIONARY, &body)
}

#[test]
fn hostile_dictionary_pages() {
    let optional = column(PhysicalType::INT32, 1, 0);
    let none = CompressionCodec::UNCOMPRESSED;
    let targets: Vec<DataType> = KEYS
        .iter()
        .flat_map(|k| {
            [
                dict_type(k, &DataType::Int32),
                dict_type(k, &DataType::Int64),
            ]
        })
        .collect();
    let rng = &mut StdRng::seed_from_u64(35);

    for target in &targets {
        // An index past the dictionary: the first half reads
        let chunk = [dictionary(2, &int32s(&[10, 20])), indices_page(1, 9)].concat();
        let mut r = reader(chunk.clone(), &optional, &meta(4, none), target).unwrap();
        assert_eq!(r.read(2).unwrap().len(), 2);
        assert!(r.read(2).is_err());
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        assert!(r.read(4).is_err());

        // No dictionary page, or one after the page that needs it
        let chunk = indices_page(0, 0);
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        assert!(r.read(4).is_err());
        let chunk = [indices_page(0, 0), dictionary(1, &int32s(&[1]))].concat();
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        assert!(r.read(4).is_err());
        let chunk = [indices_page(0, 0), dictionary(1, &int32s(&[1]))].concat();
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        let _ = drain(&mut r, rng);

        // A dictionary of no value: no index fits, but nulls read
        let chunk = [dictionary(0, &[]), indices_page(0, 0)].concat();
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        assert!(r.read(4).is_err());
        let mut nulls = v1_levels(&rle_run(4, 0));
        nulls.push(1);
        let chunk = [
            dictionary(0, &[]),
            plain_v1(4, Encoding::RLE_DICTIONARY, &nulls),
        ]
        .concat();
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        let got = r.read(4).unwrap();
        assert_eq!(got.null_count(), 4);
        assert_eq!(got.as_any_dictionary().values().len(), 0);

        // A dictionary page that claims more values than it holds, or
        // billions of them
        for claim in [3, 1 << 20, i32::MAX as u32] {
            let chunk = [dictionary(claim, &int32s(&[10, 20])), indices_page(0, 1)].concat();
            let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
            assert!(r.read(4).is_err(), "{claim}");
        }

        // Skipped whole, a page is not decoded, nor its dictionary
        let chunk = [dictionary(1 << 20, &int32s(&[10])), indices_page(0, 0)].concat();
        let mut r = reader(chunk, &optional, &meta(4, none), target).unwrap();
        assert_eq!(r.skip(4).unwrap(), 4);
    }

    // A dictionary of booleans reads as one (the format allows it)
    let boolean = column(PhysicalType::BOOLEAN, 0, 0);
    let chunk = [
        dictionary(2, &[0b10]),
        plain_v1(3, Encoding::RLE_DICTIONARY, &[1, 3, 0b011]),
    ]
    .concat();
    let target = dict_type(&DataType::Int8, &DataType::Boolean);
    let got = reader(chunk, &boolean, &meta(3, none), &target)
        .unwrap()
        .read(3)
        .unwrap();
    let want: ArrayRef = Arc::new(arrow_array::BooleanArray::from(vec![true, true, false]));
    assert_unpacks_to(&got, &want, &"booleans");

    // A dictionary of dictionaries, a key that is not an integer
    let nested = dict_type(
        &DataType::Int8,
        &dict_type(&DataType::Int8, &DataType::Int32),
    );
    let float = dict_type(&DataType::Float32, &DataType::Int32);
    for target in [nested, float] {
        let chunk = indices_page(0, 0);
        assert!(reader(chunk, &optional, &meta(4, none), &target).is_err());
    }
}

#[test]
fn truncated_and_corrupted_dictionary_chunks() {
    let mut rng = StdRng::seed_from_u64(36);
    for (i, data_type) in [
        DataType::Int32,
        DataType::Utf8,
        DataType::Utf8View,
        DataType::FixedSizeBinary(4),
        DataType::Float64,
    ]
    .into_iter()
    .enumerate()
    {
        let array = array(&mut rng, &data_type, 120, 0.3, 30);
        let settings = Settings {
            dictionary: true,
            dictionary_page_size: [64, 1 << 20][i % 2],
            page_rows: 25,
            write_batch: 5,
            ..Settings::random(&mut rng)
        };
        let file = write_arrow_rs(&array, &settings, &mut rng);
        let key = &KEYS[i % KEYS.len()];
        let target = dict_type(key, &data_type);
        for chunk in chunks(&file) {
            for len in 0..chunk.data.len() {
                let data = chunk.data.slice(..len);
                if let Ok(mut r) = chunk.reader_with(data, &target, &ChunkOptions::default()) {
                    assert!(drain(&mut r, &mut rng).is_err(), "{target} cut at {len}");
                }
            }
            for _ in 0..300 {
                let mut data = chunk.data.to_vec();
                for _ in 0..rng.random_range(1..4) {
                    let at = rng.random_range(0..data.len());
                    data[at] ^= 1 << rng.random_range(0..8);
                }
                if let Ok(mut r) =
                    chunk.reader_with(Bytes::from(data), &target, &ChunkOptions::default())
                {
                    let _ = drain(&mut r, &mut rng);
                }
            }
        }
    }
}

#[test]
fn pages_of_every_kind_in_one_chunk_as_a_dictionary() {
    // The dictionary pages of a chunk, then PLAIN pages and pages of each
    // other encoding, with the dictionary-encoded pages again after each
    use parquet::basic::Encoding as E;
    let mut rng = StdRng::seed_from_u64(37);
    for data_type in [
        DataType::Int32,
        DataType::Utf8,
        DataType::FixedSizeBinary(3),
    ] {
        let physical = super::generate::physical_of(&data_type);
        let mut encodings = vec![None, Some(E::PLAIN)];
        encodings.extend(
            super::generate::other_encodings(physical)
                .iter()
                .map(|&e| Some(e)),
        );
        let mut parts = Vec::new();
        for encoding in encodings {
            let array = array(&mut rng, &data_type, 300, 0.2, 30);
            let settings = Settings {
                dictionary: encoding.is_none(),
                dictionary_page_size: 1 << 20,
                encoding: encoding.or(Some(E::PLAIN)),
                codec: "uncompressed",
                page_rows: 50,
                row_group_rows: 1 << 20,
                required: false,
                ..Settings::random(&mut rng)
            };
            let file = write_arrow_rs(&array, &settings, &mut rng);
            parts.push((reference(&file), chunks(&file).remove(0)));
        }
        let (dict_values, dict_chunk) = &parts[0];
        let pages = super::differential::page_bodies(&dict_chunk.data);
        let data_pages = dict_chunk.data.slice(pages[0].1 + pages[0].2..);
        let mut data = dict_chunk.data.to_vec();
        let mut arrays = vec![Arc::clone(dict_values)];
        for (values, chunk) in &parts[1..] {
            data.extend_from_slice(&chunk.data);
            data.extend_from_slice(&data_pages);
            arrays.push(Arc::clone(values));
            arrays.push(Arc::clone(dict_values));
        }
        let rows: usize = arrays.iter().map(|a| a.len()).sum();
        let chunk = TestChunk {
            data: Bytes::from(data),
            column: Arc::clone(&dict_chunk.column),
            meta: super::ChunkMeta {
                num_values: rows as u64,
                num_rows: rows as u64,
                ..dict_chunk.meta.clone()
            },
            rows,
        };
        let want = {
            let data: Vec<_> = arrays.iter().map(|a| a.to_data()).collect();
            let mut m = MutableArrayData::new(data.iter().collect(), false, rows);
            for (i, a) in arrays.iter().enumerate() {
                m.try_extend(i, 0, a.len()).unwrap();
            }
            make_array(m.freeze())
        };
        for key in [DataType::Int16, DataType::UInt64] {
            let target = dict_type(&key, &data_type);
            for _ in 0..4 {
                compare_dictionary(
                    &chunk,
                    &target,
                    &want,
                    0,
                    &mut rng,
                    &ChunkOptions::default(),
                );
            }
        }
    }
}

#[test]
fn views_of_a_dictionary_point_into_its_page() {
    let mut rng = StdRng::seed_from_u64(38);
    let values: ArrayRef = Arc::new(arrow_array::StringViewArray::from_iter_values(
        (0..300).map(|i| format!("a value longer than twelve bytes {}", i % 7)),
    ));
    let settings = Settings {
        v2: false,
        codec: "uncompressed",
        dictionary: true,
        dictionary_page_size: 1 << 20,
        page_rows: 20_000,
        row_group_rows: 1 << 20,
        ..Settings::random(&mut rng)
    };
    let file = write_arrow_rs(&values, &settings, &mut rng);
    let chunk = &chunks(&file)[0];
    let target = dict_type(&DataType::Int8, &DataType::Utf8View);
    let got = chunk.reader(&target).unwrap().read(300).unwrap();
    assert_unpacks_to(&got, &values, &"views");
    let dict = got.as_any_dictionary();
    assert_eq!(dict.values().len(), 7);
    let views = dict.values().as_string_view();
    let range = chunk.data.as_ptr_range();
    assert!(
        views
            .data_buffers()
            .iter()
            .all(|b| range.contains(&b.as_ptr()))
    );
}

// ---------------------------------------------------------------------------
// Dictionary leaves of nested fields

/// A file of one column `l`, `list<binary>` (of `len` bytes each if
/// `fixed`, as `fixed_size_binary(len)`): a row of `copies` copies of one
/// value of `len` bytes, in a dictionary-encoded page, then `rows` rows of
/// one distinct value each, in PLAIN pages (the chunk falls back).
fn keys_then_values(len: usize, copies: usize, rows: usize, fixed: bool) -> Bytes {
    use arrow_array::{FixedSizeBinaryArray, ListArray, RecordBatch};
    use arrow_buffer::OffsetBuffer;
    let value = |i: usize| -> Vec<u8> {
        match (i, fixed) {
            (0, _) => vec![b'x'; len],
            (i, true) => {
                let mut v = vec![0u8; len];
                v[..8].copy_from_slice(&(i as u64).to_le_bytes());
                v
            }
            (i, false) => format!("value {i}").into_bytes(),
        }
    };
    let values: Vec<Vec<u8>> = std::iter::repeat_n(value(0), copies)
        .chain((1..=rows).map(value))
        .collect();
    let values: ArrayRef = match fixed {
        true => Arc::new(FixedSizeBinaryArray::try_from_iter(values.iter()).unwrap()),
        false => Arc::new(arrow_array::BinaryArray::from_iter_values(values.iter())),
    };
    let item = Arc::new(arrow_schema::Field::new(
        "item",
        values.data_type().clone(),
        true,
    ));
    let offsets: Vec<i32> = std::iter::once(0)
        .chain((0..=rows).map(|r| (copies + r) as i32))
        .collect();
    let list = ListArray::new(item, OffsetBuffer::new(offsets.into()), values, None);
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_dictionary_page_size_limit(len / 2)
        .set_write_batch_size(copies)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);

    let data = &chunks(&file)[0].data;
    let encodings: Vec<_> = super::differential::page_bodies(data)
        .iter()
        .filter_map(|&(at, _, _)| {
            let options = par1_format::page_header::PageHeaderOptions::new();
            let (header, _) =
                par1_format::page_header::decode_page_header(&data[at..], &options).unwrap();
            match header.kind {
                par1_format::page_header::PageKind::DataPage(h) => h.encoding.known(),
                _ => None,
            }
        })
        .collect();
    assert_eq!(encodings.first(), Some(&Encoding::RLE_DICTIONARY));
    assert_eq!(encodings.last(), Some(&Encoding::PLAIN));
    file
}

/// Finding: a batch of a nested leaf read as a dictionary that went on from
/// dictionary-encoded pages to PLAIN ones copied the dictionary's value of
/// every slot before it (and again to join them with the values after), so
/// that a few bytes of indices could claim millions of copies of one large
/// value. A batch's dictionary now takes each value of a dictionary at most
/// once a segment of keys.
#[test]
fn keys_then_values_in_a_leaf_copy_no_value_per_slot() {
    use crate::metadata::OpenOptions;
    use crate::reader::{ParquetReader, ReadOptions};
    for (fixed, len, copies, rows) in [(false, 4096, 1000, 400), (true, 1024, 1000, 50)] {
        let file = keys_then_values(len, copies, rows, fixed);
        let value = match fixed {
            true => DataType::FixedSizeBinary(len as i32),
            false => DataType::LargeBinary,
        };
        let want = reference(&file);
        for key in [DataType::Int32, DataType::UInt16] {
            let item = arrow_schema::Field::new("item", dict_type(&key, &value), true);
            let schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                "l",
                DataType::List(Arc::new(item)),
                true,
            )]));
            let metadata = ParquetReader::open_metadata(&file, OpenOptions::default())
                .unwrap()
                .with_requested_schema(&par1_arrow::schema_from_arrow(&schema).unwrap())
                .unwrap();
            let _ = crate::value::dict::most_built();
            let batches: Vec<_> = ParquetReader::from_metadata(
                file.clone(),
                metadata,
                ReadOptions::new().with_batch_size(8192),
            )
            .unwrap()
            .map(|batch| batch.and_then(par1_arrow::convert::batch_to_arrow))
            .collect::<Result<_, _>>()
            .unwrap();
            let most = crate::value::dict::most_built();
            assert_eq!(batches.len(), 1);
            // The values of the list: the dictionary's value once, and those
            // of the PLAIN pages
            let list = batches[0].column(0).as_list::<i32>();
            assert_eq!(list.len(), rows + 1);
            let elements = list.values();
            assert_eq!(elements.len(), copies + rows);
            let plain = unpack(elements);
            let expect = want.as_list::<i32>().values();
            match fixed {
                true => assert_eq!(plain.as_fixed_size_binary(), expect.as_fixed_size_binary()),
                false => assert!(
                    plain
                        .as_binary::<i64>()
                        .iter()
                        .eq(expect.as_binary::<i32>().iter())
                ),
            }
            let fallback = match fixed {
                true => rows * len,
                false => rows * 16,
            };
            assert!(
                most <= 2 * (len + fallback) + (16 << 10),
                "{value} keys {key}: {most} bytes built for {copies} copies of {len} bytes"
            );
        }
    }
}
