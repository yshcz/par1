//! Representation independence. One logical column is
//! written once as a single plain array, and again split into random batches,
//! each in a random physical representation (offset widths, views,
//! dictionaries with every key width, shared / fresh / sliced dictionaries
//! with duplicate, unreferenced, extreme and null entries, null keys with
//! garbage key values, run-end encoded arrays sliced inside runs). The data
//! pages, dictionary pages, column and offset indexes (everything before the
//! footer) must be byte-identical, and the mixed file must satisfy the
//! invariants and read back as the logical data.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fam {
    Str,
    Bin,
    I32,
    I64,
    U32,
    U64,
    I8,
    U16,
    F32,
    F64,
    Date64,
    Dec9,
    Dec18,
    Fsb3,
    Fsb1,
    Dec30,
    Dec256,
    F16,
    Bool,
}

const FAMS: [Fam; 19] = [
    Fam::Bool,
    Fam::Str,
    Fam::Bin,
    Fam::I32,
    Fam::I64,
    Fam::U32,
    Fam::U64,
    Fam::I8,
    Fam::U16,
    Fam::F32,
    Fam::F64,
    Fam::Date64,
    Fam::Dec9,
    Fam::Dec18,
    Fam::Fsb3,
    Fam::Fsb1,
    Fam::Dec30,
    Fam::Dec256,
    Fam::F16,
];

impl Fam {
    fn data_type(self) -> DataType {
        match self {
            Fam::Str => DataType::Utf8,
            Fam::Bin => DataType::Binary,
            Fam::I32 => DataType::Int32,
            Fam::I64 => DataType::Int64,
            Fam::U32 => DataType::UInt32,
            Fam::U64 => DataType::UInt64,
            Fam::I8 => DataType::Int8,
            Fam::U16 => DataType::UInt16,
            Fam::F32 => DataType::Float32,
            Fam::F64 => DataType::Float64,
            Fam::Date64 => DataType::Date64,
            Fam::Dec9 => DataType::Decimal128(9, 2),
            Fam::Dec18 => DataType::Decimal64(18, 3),
            Fam::Fsb3 => DataType::FixedSizeBinary(3),
            Fam::Fsb1 => DataType::FixedSizeBinary(1),
            Fam::Dec30 => DataType::Decimal128(30, 4),
            Fam::Dec256 => DataType::Decimal256(60, 1),
            Fam::F16 => DataType::Float16,
            Fam::Bool => DataType::Boolean,
        }
    }

    /// Byte-array layouts interchangeable with this family's type.
    fn layouts(self) -> Vec<DataType> {
        match self {
            Fam::Str => vec![DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View],
            Fam::Bin => vec![
                DataType::Binary,
                DataType::LargeBinary,
                DataType::BinaryView,
            ],
            f => vec![f.data_type()],
        }
    }
}

/// The value of id `id`; injective per family. Low ids are extremes.
fn str_of(id: u64, style: u8) -> Vec<u8> {
    match id {
        0 => vec![],
        1 => vec![0xff; 40],
        2 => b"a".to_vec(),
        _ => match style {
            // shared long prefixes
            0 => format!("common-prefix-common-prefix-{id:08}").into_bytes(),
            1 => format!("{id:x}").into_bytes(),
            _ => {
                let mut v = format!("p{}", id % 7).into_bytes();
                v.extend(std::iter::repeat_n(b'z', (id % 50) as usize));
                v.extend(format!("{id}").into_bytes());
                v
            }
        },
    }
}

fn make(dt: &DataType, ids: &[Option<u64>], style: u8) -> ArrayRef {
    use DataType::*;
    let i64v = |id: u64| -> i64 {
        match id {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => 0,
            3 => -1,
            _ => {
                let x = (id as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as i64);

                if style == 0 {
                    (id as i64) * 3 - 1000
                } else {
                    x
                }
            }
        }
    };

    match dt {
        Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView => {
            let v: Vec<Option<Vec<u8>>> = ids.iter().map(|i| i.map(|i| str_of(i, style))).collect();
            let utf8 = matches!(dt, Utf8 | LargeUtf8 | Utf8View);
            let v: Vec<Option<Vec<u8>>> = if utf8 {
                v.into_iter()
                    .map(|o| {
                        o.map(|b| {
                            if b.iter().all(|c| *c < 0x80) {
                                b
                            } else {
                                "\u{10ffff}\u{10ffff}".as_bytes().to_vec()
                            }
                        })
                    })
                    .collect()
            } else {
                v
            };

            match dt {
                Utf8 => Arc::new(StringArray::from_iter(
                    v.iter()
                        .map(|o| o.as_ref().map(|b| std::str::from_utf8(b).unwrap())),
                )),
                LargeUtf8 => Arc::new(LargeStringArray::from_iter(
                    v.iter()
                        .map(|o| o.as_ref().map(|b| std::str::from_utf8(b).unwrap())),
                )),
                Utf8View => Arc::new(StringViewArray::from_iter(
                    v.iter()
                        .map(|o| o.as_ref().map(|b| std::str::from_utf8(b).unwrap())),
                )),
                Binary => Arc::new(BinaryArray::from_iter(v.iter().map(|o| o.as_deref()))),
                LargeBinary => {
                    Arc::new(LargeBinaryArray::from_iter(v.iter().map(|o| o.as_deref())))
                }
                _ => Arc::new(BinaryViewArray::from_iter(v.iter().map(|o| o.as_deref()))),
            }
        }
        Boolean => Arc::new(BooleanArray::from_iter(ids.iter().map(|i| {
            i.map(|i| {
                if style == 0 {
                    (i / 37) % 2 == 1
                } else {
                    i % 3 == 1
                }
            })
        }))),
        Int32 => Arc::new(Int32Array::from_iter(
            ids.iter().map(|i| i.map(|i| i64v(i) as i32)),
        )),
        Int64 => Arc::new(Int64Array::from_iter(ids.iter().map(|i| i.map(i64v)))),
        UInt32 => Arc::new(UInt32Array::from_iter(
            ids.iter().map(|i| i.map(|i| i64v(i) as u32)),
        )),
        UInt64 => Arc::new(UInt64Array::from_iter(
            ids.iter().map(|i| i.map(|i| i64v(i) as u64)),
        )),
        Int8 => Arc::new(Int8Array::from_iter(
            ids.iter().map(|i| i.map(|i| i64v(i) as i8)),
        )),
        UInt16 => Arc::new(UInt16Array::from_iter(
            ids.iter().map(|i| i.map(|i| i64v(i) as u16)),
        )),
        Date64 => Arc::new(Date64Array::from_iter(
            ids.iter()
                .map(|i| i.map(|i| (i64v(i) % 1_000_000) * 86_400_000)),
        )),
        Float32 | Float64 | Float16 => {
            let f = |id: u64| -> f64 {
                match id {
                    0 => f64::NAN,
                    1 => -0.0,
                    2 => 0.0,
                    3 => f64::INFINITY,
                    4 => f64::NEG_INFINITY,
                    _ => ((i64v(id) % 100_000) as f64) / 8.0,
                }
            };

            match dt {
                Float32 => Arc::new(Float32Array::from_iter(
                    ids.iter().map(|i| i.map(|i| f(i) as f32)),
                )),
                Float64 => Arc::new(Float64Array::from_iter(ids.iter().map(|i| i.map(f)))),
                _ => Arc::new(Float16Array::from_iter(ids.iter().map(|i| {
                    i.map(|i| F16::from_f64(if i > 4 { (i % 2000) as f64 / 4.0 } else { f(i) }))
                }))),
            }
        }
        Decimal128(p, s) => {
            let bound = 10i128.pow(*p as u32) - 1;

            Arc::new(
                Decimal128Array::from_iter(ids.iter().map(|i| {
                    i.map(|i| match i {
                        0 => -bound,
                        1 => bound,
                        _ => (i64v(i) as i128) % bound,
                    })
                }))
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            )
        }
        Decimal64(p, s) => {
            let bound = 10i64.pow(*p as u32) - 1;

            Arc::new(
                Decimal64Array::from_iter(ids.iter().map(|i| {
                    i.map(|i| match i {
                        0 => -bound,
                        1 => bound,
                        _ => i64v(i) % bound,
                    })
                }))
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            )
        }
        Decimal256(p, s) => Arc::new(
            Decimal256Array::from_iter(ids.iter().map(|i| {
                i.map(|i| match i {
                    0 => i256::from_i128(-(10i128.pow(38) - 1))
                        .wrapping_mul(i256::from_i128(10i128.pow(21))),
                    1 => i256::from_i128(10i128.pow(38) - 1)
                        .wrapping_mul(i256::from_i128(10i128.pow(21))),
                    _ => i256::from_i128(i64v(i) as i128 * 1_000_003),
                })
            }))
            .with_precision_and_scale(*p, *s)
            .unwrap(),
        ),
        FixedSizeBinary(w) => {
            let w = *w as usize;
            let vals: Vec<Option<Vec<u8>>> = ids
                .iter()
                .map(|i| {
                    i.map(|i| {
                        let b = match i {
                            0 => 0u64,
                            1 => u64::MAX,
                            _ => i64v(i) as u64,
                        };

                        b.to_be_bytes()[8 - w..].to_vec()
                    })
                })
                .collect();

            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(vals.into_iter(), w as i32)
                    .unwrap(),
            )
        }
        d => panic!("{d}"),
    }
}

/// Ids distinct per family's value space (FSB1 has 256 values, Int8 256, U16 65536, F16 ~2000).
fn canon(fam: Fam, id: u64) -> u64 {
    match fam {
        Fam::Fsb1 | Fam::I8 => {
            // values: i64v(id) as u8 -- not injective; restrict ids to < 5 or style0 small
            id
        }
        _ => id,
    }
}

#[derive(Debug, Clone)]
struct Column {
    fam: Fam,
    style: u8,
    ids: Vec<Option<u64>>,
    /// For a list column: offsets over `ids` and list validity.
    lists: Option<(Vec<i32>, Vec<bool>)>,
}

impl Column {
    fn rows(&self) -> usize {
        match &self.lists {
            Some((o, _)) => o.len() - 1,
            None => self.ids.len(),
        }
    }
}

fn key_types(entries: usize) -> Vec<DataType> {
    use DataType::*;
    let mut v = vec![Int16, Int32, Int64, UInt16, UInt32, UInt64];

    if entries <= 127 {
        v.push(Int8);
    }

    if entries <= 255 {
        v.push(UInt8);
    }

    v
}

/// Keys of type `kt`; null rows hold garbage key values.
fn keys_array(kt: &DataType, keys: &[Option<usize>], rng: &mut StdRng) -> ArrayData {
    let valid: Vec<bool> = keys.iter().map(|k| k.is_some()).collect();
    let nulls = if valid.iter().all(|v| *v) {
        None
    } else {
        Some(NullBuffer::from(valid))
    };

    macro_rules! k {
        ($a:ty, $t:ty, $garbage:expr) => {{
            let v: Vec<$t> = keys
                .iter()
                .map(|k| match k {
                    Some(k) => *k as $t,
                    None => {
                        let g: [$t; 3] = $garbage;
                        g[rng.random_range(0..3)]
                    }
                })
                .collect();

            <$a>::new(ScalarBuffer::from(v), nulls.clone()).to_data()
        }};
    }

    match kt {
        DataType::Int8 => k!(Int8Array, i8, [-128, 127, -1]),
        DataType::Int16 => k!(Int16Array, i16, [i16::MIN, i16::MAX, -1]),
        DataType::Int32 => k!(Int32Array, i32, [i32::MIN, i32::MAX, -7]),
        DataType::Int64 => k!(Int64Array, i64, [i64::MIN, i64::MAX, -7]),
        DataType::UInt8 => k!(UInt8Array, u8, [255, 254, 200]),
        DataType::UInt16 => k!(UInt16Array, u16, [u16::MAX, 60000, 1000]),
        DataType::UInt32 => k!(UInt32Array, u32, [u32::MAX, u32::MAX - 1, 1 << 31]),
        DataType::UInt64 => k!(UInt64Array, u64, [u64::MAX, 1 << 40, 1 << 33]),
        k => panic!("{k}"),
    }
}

fn dictionary_of(kt: &DataType, keys: ArrayData, values: &ArrayRef) -> ArrayRef {
    let t = DataType::Dictionary(Box::new(kt.clone()), Box::new(values.data_type().clone()));
    let data = keys
        .into_builder()
        .data_type(t)
        .child_data(vec![values.to_data()])
        .build()
        .unwrap();

    make_array(data)
}

/// The entries of a dictionary covering `ids`: shuffled, some duplicated,
/// with unreferenced extras (extreme ids too) and maybe a null entry.
fn entry_ids(
    fam: Fam,
    ids: &[Option<u64>],
    rng: &mut StdRng,
    max_entries: usize,
) -> Vec<Option<u64>> {
    let mut distinct: Vec<u64> = ids.iter().flatten().copied().collect();
    distinct.sort_unstable();
    distinct.dedup();
    let mut e: Vec<Option<u64>> = distinct.iter().map(|&i| Some(i)).collect();
    let room = max_entries.saturating_sub(e.len());
    let dups = rng.random_range(0..=room.min(8));

    for _ in 0..dups {
        if !distinct.is_empty() {
            e.push(Some(distinct[rng.random_range(0..distinct.len())]));
        }
    }

    let room = max_entries.saturating_sub(e.len());
    let extras = rng.random_range(0..=room.min(6));

    for _ in 0..extras {
        // Unreferenced: extremes (ids 0..5) when not used, or fresh ids
        let id = if rng.random_bool(0.5) {
            rng.random_range(0..5)
        } else {
            900_000 + rng.random_range(0..1000)
        };

        if !distinct.contains(&id) && !matches!(fam, Fam::Fsb1 | Fam::I8) {
            e.push(Some(id));
        }
    }

    if e.len() < max_entries && rng.random_bool(0.4) {
        e.push(None);
    }

    // shuffle
    for i in (1..e.len()).rev() {
        let j = rng.random_range(0..=i);
        e.swap(i, j);
    }

    e
}

/// A dictionary array of `ids` with the entries `entries` (as built by `entry_ids`).
fn keyed_over(
    fam: Fam,
    style: u8,
    ids: &[Option<u64>],
    entries: &[Option<u64>],
    values: &ArrayRef,
    kt: &DataType,
    rng: &mut StdRng,
) -> ArrayRef {
    let _ = (fam, style);
    let null_entry = entries.iter().position(|e| e.is_none());
    let keys: Vec<Option<usize>> = ids
        .iter()
        .map(|id| match id {
            None => match null_entry {
                Some(p) if rng.random_bool(0.5) => Some(p),
                _ => None,
            },
            Some(id) => {
                let cands: Vec<usize> = entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| **e == Some(*id))
                    .map(|(i, _)| i)
                    .collect();

                Some(cands[rng.random_range(0..cands.len())])
            }
        })
        .collect();

    let keys = keys_array(kt, &keys, rng);
    dictionary_of(kt, keys, values)
}

/// A run-end encoded array of `window[lo..]`, sliced to `len` rows.
fn ree_of(
    fam: Fam,
    style: u8,
    window: &[Option<u64>],
    lo: usize,
    len: usize,
    vt: &DataType,
    rng: &mut StdRng,
) -> ArrayRef {
    let mut run_ids: Vec<Option<u64>> = vec![];
    let mut ends: Vec<i64> = vec![];
    for (i, id) in window.iter().enumerate() {
        let same = run_ids.last() == Some(id) && rng.random_bool(0.8);

        if same {
            *ends.last_mut().unwrap() = i as i64 + 1;
        } else {
            run_ids.push(*id);
            ends.push(i as i64 + 1);
        }
    }

    let _ = fam;
    let values = make(vt, &run_ids, style);
    let total = window.len();
    let r: ArrayRef = match rng.random_range(0..3) {
        0 if total < 30000 => Arc::new(
            RunArray::<Int16Type>::try_new(
                &Int16Array::from_iter_values(ends.iter().map(|e| *e as i16)),
                &values,
            )
            .unwrap(),
        ),
        1 => Arc::new(
            RunArray::<Int32Type>::try_new(
                &Int32Array::from_iter_values(ends.iter().map(|e| *e as i32)),
                &values,
            )
            .unwrap(),
        ),
        _ => Arc::new(
            RunArray::<Int64Type>::try_new(
                &Int64Array::from_iter_values(ends.iter().copied()),
                &values,
            )
            .unwrap(),
        ),
    };

    r.slice(lo, len)
}

struct Shared {
    entries: Vec<Option<u64>>,
    values: ArrayRef,
    kt: DataType,
}

/// The leaf values `ids[s..e]` of the column in a random representation.
fn leaf_repr(
    col: &Column,
    s: usize,
    e: usize,
    shared: Option<&Shared>,
    rng: &mut StdRng,
) -> (ArrayRef, String) {
    let ids = &col.ids[s..e];

    if col.fam == Fam::Bool {
        let a = make(&DataType::Boolean, ids, col.style);
        // sometimes sliced out of a larger array, so that bits start mid-byte
        if rng.random_bool(0.5) {
            let mut w = vec![Some(0); 5];
            w.extend_from_slice(ids);
            return (
                make(&DataType::Boolean, &w, col.style).slice(5, ids.len()),
                "bool sliced".into(),
            );
        }
        return (a, "bool".into());
    }

    let layouts = col.fam.layouts();
    let vt = layouts[rng.random_range(0..layouts.len())].clone();

    match rng.random_range(0..6) {
        0 => (make(&vt, ids, col.style), format!("plain {vt}")),
        1 | 2 => {
            // fresh dictionary
            let entries = entry_ids(col.fam, ids, rng, 3000);

            if entries.len() > 3000 {
                return (make(&vt, ids, col.style), format!("plain {vt}"));
            }

            let kts = key_types(entries.len());
            let kt = kts[rng.random_range(0..kts.len())].clone();

            // sliced values array: prepend junk then slice it off
            let values = if rng.random_bool(0.3) {
                let junk: Vec<Option<u64>> = (0..3).map(|i| Some(777_000 + i)).collect();
                let mut all = junk.clone();
                all.extend_from_slice(&entries);
                make(&vt, &all, col.style).slice(3, entries.len())
            } else {
                make(&vt, &entries, col.style)
            };

            (
                keyed_over(col.fam, col.style, ids, &entries, &values, &kt, rng),
                format!("dict<{kt},{vt}> {} entries", entries.len()),
            )
        }
        3 => match shared {
            Some(sh) => (
                keyed_over(
                    col.fam,
                    col.style,
                    ids,
                    &sh.entries,
                    &sh.values,
                    &sh.kt,
                    rng,
                ),
                format!("shared dict<{}>", sh.kt),
            ),
            None => (make(&vt, ids, col.style), format!("plain {vt}")),
        },
        _ => {
            // run-end encoded over a wider window
            let lo = s.saturating_sub(rng.random_range(0..3));
            let hi = (e + rng.random_range(0..3)).min(col.ids.len());
            let vt = if col.fam == Fam::Str && rng.random_bool(0.5) {
                DataType::Utf8View
            } else {
                vt
            };

            (
                ree_of(
                    col.fam,
                    col.style,
                    &col.ids[lo..hi],
                    s - lo,
                    e - s,
                    &vt,
                    rng,
                ),
                format!("ree {vt}"),
            )
        }
    }
}

fn gen_column(fam: Fam, rng: &mut StdRng, rows: usize) -> Column {
    let style = rng.random_range(0..3);
    let cardinality: u64 = match rng.random_range(0..4) {
        0 => 6,
        1 => 100,
        2 => 2000,
        _ => 100_000,
    };

    let cardinality = match fam {
        Fam::Fsb1 | Fam::I8 => cardinality.min(5),
        Fam::F16 => cardinality.min(1500),
        _ => cardinality,
    };

    let null_p = [0.0, 0.1, 0.5, 0.97][rng.random_range(0..4)];
    let sorted = rng.random_bool(0.2);
    let mut ids: Vec<Option<u64>> = (0..rows)
        .map(|i| {
            (!rng.random_bool(null_p)).then(|| {
                if sorted {
                    (i as u64 * cardinality / rows as u64).max(5)
                } else {
                    rng.random_range(0..cardinality)
                }
            })
        })
        .collect();

    let _ = canon(fam, 0);

    // occasional all-null stretch
    if rng.random_bool(0.3) && rows > 3000 {
        let s = rng.random_range(0..rows - 2500);
        for id in &mut ids[s..s + 2500] {
            *id = None;
        }
    }

    Column {
        fam,
        style,
        ids,
        lists: None,
    }
}

fn listify(mut col: Column, rng: &mut StdRng) -> Column {
    let n = col.ids.len() as i32;
    let mut offsets = vec![0i32];
    let mut valid = vec![];
    while *offsets.last().unwrap() < n {
        let last = *offsets.last().unwrap();
        let null = rng.random_bool(0.1);
        let len = if null {
            0
        } else {
            [0, 1, 2, 3, 7, 40][rng.random_range(0..6)]
        };

        offsets.push((last + len).min(n));
        valid.push(!null);
    }

    col.lists = Some((offsets, valid));
    col
}

fn plain_array(col: &Column) -> ArrayRef {
    let leaf = make(&col.fam.data_type(), &col.ids, col.style);
    wrap(col, 0, col.rows(), leaf)
}

/// Rows `r0..r1` of the column, with `leaf` the leaf values of those rows.
fn wrap(col: &Column, r0: usize, r1: usize, leaf: ArrayRef) -> ArrayRef {
    match &col.lists {
        None => leaf,
        Some((offsets, valid)) => {
            let base = offsets[r0];
            let o: Vec<i32> = offsets[r0..=r1].iter().map(|x| x - base).collect();
            let field = Arc::new(Field::new_list_field(leaf.data_type().clone(), true));
            Arc::new(ListArray::new(
                field,
                OffsetBuffer::new(o.into()),
                leaf,
                Some(NullBuffer::from(valid[r0..r1].to_vec())),
            ))
        }
    }
}

fn leaf_range(col: &Column, r0: usize, r1: usize) -> (usize, usize) {
    match &col.lists {
        None => (r0, r1),
        Some((o, _)) => (o[r0] as usize, o[r1] as usize),
    }
}

fn random_props(fam: Fam, rng: &mut StdRng) -> (WriterProperties, String) {
    let mut b = WriterProperties::builder();
    let mut d = vec![];
    let v2 = rng.random_bool(0.5);

    if v2 {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
        d.push("v2".to_string());
    }

    match rng.random_range(0..5) {
        0 => {
            b = b.set_dictionary_enabled(false);
            d.push("nodict".into());
        }
        1 => {
            let l = [16, 200, 1500][rng.random_range(0..3)];
            b = b.set_dictionary_page_size_limit(l);
            d.push(format!("dictlimit={l}"));
        }
        _ => {}
    }

    if rng.random_bool(0.5) {
        let l = [64, 700, 5000][rng.random_range(0..3)];
        b = b.set_data_page_size_limit(l);
        d.push(format!("pagebytes={l}"));
    }

    if rng.random_bool(0.4) {
        let l = [1, 33, 1024, 3000][rng.random_range(0..4)];
        b = b.set_data_page_row_count_limit(l);
        d.push(format!("pagerows={l}"));
    }

    if rng.random_bool(0.3) {
        let l = [1000, 4097][rng.random_range(0..2)];
        b = b.set_max_row_group_row_count(Some(l));
        d.push(format!("rgrows={l}"));
    }

    if rng.random_bool(0.5) {
        let encs: Vec<Encoding> = match fam {
            Fam::Str | Fam::Bin => vec![
                Encoding::PLAIN,
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
                Encoding::DELTA_BYTE_ARRAY,
            ],
            Fam::Bool => vec![Encoding::PLAIN, Encoding::RLE],
            Fam::F32 | Fam::F64 => vec![Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT],
            Fam::Fsb3 | Fam::Fsb1 | Fam::Dec30 | Fam::Dec256 | Fam::F16 => {
                vec![
                    Encoding::PLAIN,
                    Encoding::DELTA_BYTE_ARRAY,
                    Encoding::BYTE_STREAM_SPLIT,
                ]
            }
            _ => vec![
                Encoding::PLAIN,
                Encoding::DELTA_BINARY_PACKED,
                Encoding::BYTE_STREAM_SPLIT,
            ],
        };

        let e = encs[rng.random_range(0..encs.len())];
        b = b.set_encoding(e);
        d.push(format!("{e}"));

        if (e == Encoding::DELTA_BINARY_PACKED || e == Encoding::DELTA_BYTE_ARRAY)
            && rng.random_bool(0.5)
        {
            let (bs, mb) =
                [(128, 1), (128, 4), (256, 2), (1024, 8), (2048, 1)][rng.random_range(0..5)];
            b = b.set_delta_binary_packed_encoder_options(
                parquet::file::properties::DeltaBinaryPackedEncoderOptions::try_new(bs, mb)
                    .unwrap(),
            );
            d.push(format!("dbp({bs},{mb})"));
        }
    }

    match rng.random_range(0..6) {
        0 => {
            b = b.set_statistics_enabled(EnabledStatistics::Chunk);
            d.push("stats=chunk".into());
        }
        1 => {
            b = b.set_statistics_enabled(EnabledStatistics::None);
            d.push("stats=none".into());
        }
        2 => {
            b = b.set_write_page_header_statistics(true);
            d.push("headerstats".into());
        }
        _ => {}
    }

    if rng.random_bool(0.3) {
        let t = [1, 4, 16][rng.random_range(0..3)];
        b = b
            .set_column_index_truncate_length(Some(t))
            .set_statistics_truncate_length(Some(t));
        d.push(format!("trunc={t}"));
    }

    if rng.random_bool(0.25) {
        b = b.set_compression(Compression::SNAPPY);
        d.push("snappy".into());
    }

    (b.build(), d.join(" "))
}

fn write(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> Result<Bytes, String> {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out = Vec::new();
        let mut w =
            par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props.clone()))
                .map_err(|e| format!("try_new: {e}"))?;

        for b in batches {
            w.write(b).map_err(|e| format!("write: {e}"))?;
        }

        w.close().map_err(|e| format!("close: {e}"))?;

        Ok(Bytes::from(out))
    }));

    r.unwrap_or_else(|p| {
        Err(format!(
            "PANIC {}",
            p.downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default()
        ))
    })
}

/// The file before its footer.
fn body(file: &Bytes) -> &[u8] {
    let n = file.len();
    let meta_len = u32::from_le_bytes(file[n - 8..n - 4].try_into().unwrap()) as usize;
    &file[..n - 8 - meta_len]
}

fn bits(a: &ArrayRef) -> ArrayRef {
    // floats as their bits, so NaN compares equal
    let t = match a.data_type() {
        DataType::Float32 => DataType::Int32,
        DataType::Float64 => DataType::Int64,
        DataType::Float16 => DataType::Int16,
        DataType::List(f)
            if matches!(
                f.data_type(),
                DataType::Float32 | DataType::Float64 | DataType::Float16
            ) =>
        {
            let l = a.as_list::<i32>();
            let v = bits(l.values());
            return Arc::new(ListArray::new(
                Arc::new(Field::new_list_field(v.data_type().clone(), true)),
                l.offsets().clone(),
                v,
                l.nulls().cloned(),
            ));
        }
        _ => return Arc::clone(a),
    };

    make_array(a.to_data().into_builder().data_type(t).build().unwrap())
}

pub fn one_case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let drawn = FAMS[rng.random_range(0..FAMS.len())];
    let fam = match std::env::var("PAR1_REPR_FAM") {
        Ok(f) => FAMS[f.parse::<usize>().unwrap()],
        Err(_) => drawn,
    };

    let rows = [50, 3000, 12_000, 30_000][rng.random_range(0..4)];
    let mut col = gen_column(fam, &mut rng, rows);
    let nested = rng.random_bool(0.3);

    if nested {
        col = listify(col, &mut rng);
    }

    let (props, pdesc) = random_props(fam, &mut rng);
    let ctx = format!(
        "seed {seed}: {fam:?} rows={} nested={nested} [{pdesc}]",
        col.rows()
    );

    let field_type = |leaf: DataType| match &col.lists {
        None => leaf,
        Some(_) => DataType::List(Arc::new(Field::new_list_field(leaf, true))),
    };

    let plain = plain_array(&col);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        plain.data_type().clone(),
        true,
    )]));

    let plain_batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&plain)]).unwrap();
    let reference = match write(&schema, std::slice::from_ref(&plain_batch), &props) {
        Ok(f) => f,
        Err(e) => return vec![format!("{ctx}: plain write failed: {e}")],
    };

    // a shared dictionary over all ids
    let shared = {
        let entries = entry_ids(fam, &col.ids, &mut rng, 4000);

        (entries.len() <= 4000).then(|| {
            let layouts = fam.layouts();
            let vt = layouts[rng.random_range(0..layouts.len())].clone();
            let kts = key_types(entries.len());
            let kt = kts[rng.random_range(0..kts.len())].clone();
            Shared {
                values: make(&vt, &entries, col.style),
                entries,
                kt,
            }
        })
    };

    // writer schema: sometimes a dictionary field type
    let writer_leaf = match rng.random_range(0..3) {
        0 if fam != Fam::Bool => {
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(fam.data_type()))
        }
        _ => fam.data_type(),
    };

    let wschema = Arc::new(Schema::new(vec![Field::new(
        "c",
        field_type(writer_leaf),
        true,
    )]));

    let mut batches = vec![];
    let mut descs = vec![];
    let mut r = 0;
    let total = col.rows();

    while r < total {
        let len = match rng.random_range(0..4) {
            0 => 1,
            1 => rng.random_range(0..50),
            2 => rng.random_range(0..2000),
            _ => rng.random_range(0..10_000),
        }
        .min(total - r);

        let (s, e) = leaf_range(&col, r, r + len);
        let (leaf, d) = leaf_repr(&col, s, e, shared.as_ref(), &mut rng);
        let arr = wrap(&col, r, r + len, leaf);
        let f = Field::new("c", arr.data_type().clone(), true);
        batches.push(RecordBatch::try_new(Arc::new(Schema::new(vec![f])), vec![arr]).unwrap());
        descs.push(format!("{len}:{d}"));
        r += len;
    }

    let mixed = match write(&wschema, &batches, &props) {
        Ok(f) => f,
        Err(e) => return vec![format!("{ctx}: mixed write failed: {e}; batches {descs:?}")],
    };

    let mut errs = vec![];

    if helpers::verbose() {
        eprintln!(
            "{ctx}: {} batches, {} bytes, {:?}",
            batches.len(),
            mixed.len(),
            &descs[..descs.len().min(4)]
        );
    }

    if body(&mixed) != body(&reference) {
        let (a, b) = (body(&mixed), body(&reference));
        let first = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .unwrap_or_else(|| a.len().min(b.len()));

        errs.push(format!(
            "{ctx}: bodies differ ({} vs {} bytes, first at {first}); batches {:?}",
            a.len(),
            b.len(),
            &descs[..descs.len().min(12)]
        ));
    }

    for e in invariants::failures(&mixed, Some(&props)) {
        errs.push(format!("{ctx}: invariant: {e}"));
    }

    // read back, logical
    let o = parquet::arrow::arrow_reader::ArrowReaderOptions::new().with_skip_arrow_metadata(true);
    let rd = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new_with_options(
        mixed.clone(),
        o,
    )
    .unwrap();

    let s = rd.schema().clone();
    let got: Vec<_> = rd.build().unwrap().collect::<Result<_, _>>().unwrap();
    let got = arrow::compute::concat_batches(&s, &got).unwrap();
    let want = bits(&arrow::compute::cast(&plain, got.column(0).data_type()).unwrap());

    if bits(got.column(0)).as_ref() != want.as_ref() {
        errs.push(format!("{ctx}: read back differs from the input"));
    }

    errs
}

#[test]
fn representations_do_not_change_the_file() {
    let start = helpers::seed(0);
    let count = helpers::num_cases(150);
    invariants::reference::run_seeds(start, count, one_case);
}

/// Writes `PAR1_REPR_CORPUS_N` case pairs (`sN_new.parquet` from the mixed
/// batches, `sN_old.parquet` from the reference with the plain array) to
/// the directory `PAR1_REPR_CORPUS`, for reading with other implementations.
#[test]
fn corpus() {
    let Some(dir) = std::env::var_os("PAR1_REPR_CORPUS") else {
        return;
    };

    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let start = helpers::seed(0);
    let n = helpers::env("PAR1_REPR_CORPUS_N", 300);

    for seed in start..start + n {
        let mut rng = StdRng::seed_from_u64(seed ^ 0xC0FFEE);
        let fam = FAMS[rng.random_range(0..FAMS.len())];
        let rows = [3000, 12_000, 30_000][rng.random_range(0..3)];
        let mut col = gen_column(fam, &mut rng, rows);

        if rng.random_bool(0.3) {
            col = listify(col, &mut rng);
        }

        let (props, pdesc) = random_props(fam, &mut rng);
        std::fs::write(
            dir.join(format!("s{seed}.txt")),
            format!(
                "{fam:?} rows={} nested={} [{pdesc}]\n",
                col.rows(),
                col.lists.is_some()
            ),
        )
        .unwrap();
        let plain = plain_array(&col);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            plain.data_type().clone(),
            true,
        )]));

        let plain_batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&plain)]).unwrap();
        let mut batches = vec![];
        let mut r = 0;
        while r < col.rows() {
            let len = rng.random_range(1..5000).min(col.rows() - r);
            let (s, e) = leaf_range(&col, r, r + len);
            let (leaf, _) = leaf_repr(&col, s, e, None, &mut rng);
            let arr = wrap(&col, r, r + len, leaf);
            let f = Field::new("c", arr.data_type().clone(), true);
            batches.push(RecordBatch::try_new(Arc::new(Schema::new(vec![f])), vec![arr]).unwrap());
            r += len;
        }

        let new = write(&schema, &batches, &props);
        let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut out = Vec::new();
            let mut w = parquet::arrow::ArrowWriter::try_new(
                &mut out,
                Arc::clone(&schema),
                Some(props.clone()),
            )
            .unwrap();

            w.write(&plain_batch).unwrap();
            w.close().unwrap();
            out
        }));

        if let (Ok(new), Ok(old)) = (new, old) {
            std::fs::write(dir.join(format!("s{seed}_new.parquet")), &new).unwrap();
            std::fs::write(dir.join(format!("s{seed}_old.parquet")), &old).unwrap();
        } else {
            eprintln!("seed {seed}: a writer failed");
        }
    }
}

/// Compares the chunk statistics (and the other chunk summaries) of each
/// pair in the corpus directory `PAR1_REPR_CORPUS`.
#[test]
fn corpus_statistics() {
    let Some(dir) = std::env::var_os("PAR1_REPR_CORPUS_CMP") else {
        return;
    };

    let mut diffs = 0;
    let mut same = 0;
    let mut layout = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();

        if !name.ends_with("_new.parquet") {
            continue;
        }

        let old = p.with_file_name(name.replace("_new", "_old"));
        let new = Bytes::from(std::fs::read(&p).unwrap());
        let oldb = Bytes::from(std::fs::read(&old).unwrap());
        let (a, b) = (
            helpers::read_full_metadata(&new),
            helpers::read_full_metadata(&oldb),
        );

        let (sa, sb) = (helpers::summarize(&a), helpers::summarize(&b));

        if sa.iter().map(|r| r.0).ne(sb.iter().map(|r| r.0)) {
            layout += 1;
            continue;
        }

        for (rg, (x, y)) in sa.iter().zip(&sb).enumerate() {
            if x.1 != y.1 {
                diffs += 1;
                let desc =
                    std::fs::read_to_string(p.with_file_name(name.replace("_new.parquet", ".txt")))
                        .unwrap_or_default();

                eprintln!(
                    "{name} rg {rg} [{}]:\n new {:?}\n old {:?}",
                    desc.trim(),
                    x.1,
                    y.1
                );
            } else {
                same += 1;
            }
        }
    }

    eprintln!("same {same} diffs {diffs} layout-differs {layout}");
    assert_eq!(diffs, 0);
}
