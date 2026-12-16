//! A nested-array generator built from raw `ArrayData`, independent of
//! `common::nested`, for the tests that declare `mod raw`.
//! `PAR1_RAW_STRUCTS` makes struct-only schemas without NaNs.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use arrow::datatypes::*;
use arrow_data::ArrayDataBuilder;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub struct Params {
    /// Max nesting depth of generated types.
    pub depth: usize,
    /// Probability of a null where a null is legal.
    pub null_p: f64,
    /// Probability of slicing a node out of a longer array.
    pub slice_p: f64,
    /// Probability that a null list spans child slots.
    pub gap_p: f64,
    /// Regular max list length.
    pub max_len: usize,
    /// Probability of a long list, and its max length.
    pub long_p: f64,
    pub long_len: usize,
    /// Distinct leaf values (small: dictionary friendly).
    pub cardinality: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            depth: 3,
            null_p: 0.25,
            slice_p: 0.5,
            gap_p: 0.4,
            max_len: 4,
            long_p: 0.02,
            long_len: 200,
            cardinality: 50,
        }
    }
}

pub fn leaf_types() -> Vec<DataType> {
    use DataType::*;

    vec![
        Int32,
        Int64,
        Int8,
        UInt64,
        Boolean,
        Utf8,
        LargeUtf8,
        Utf8View,
        BinaryView,
        LargeBinary,
        FixedSizeBinary(3),
        Decimal128(20, 3),
        Decimal64(10, 2),
        Float32,
        Float64,
        Float16,
        Date32,
        Timestamp(TimeUnit::Microsecond, None),
    ]
}

const NAMES: &[&str] = &["a", "b", "c_d", "x y", "e"];

pub fn random_field(rng: &mut StdRng, name: &str, depth: usize, p: &Params) -> Field {
    let nullable = rng.random_bool(0.6);
    Field::new(name, random_type(rng, depth, p), nullable)
}

pub fn random_type(rng: &mut StdRng, depth: usize, p: &Params) -> DataType {
    let leaves = leaf_types();

    if depth == 0 || rng.random_bool(0.25) {
        return leaves[rng.random_range(0..leaves.len())].clone();
    }

    let d = depth - 1;
    let item_name = ["item", "element", "x"][rng.random_range(0..3)];
    let structs_only = std::env::var_os("PAR1_RAW_STRUCTS").is_some();

    match if structs_only {
        0
    } else {
        rng.random_range(0..9)
    } {
        0 | 1 => {
            let n = rng.random_range(1..4);
            let fields: Vec<Field> = (0..n).map(|i| random_field(rng, NAMES[i], d, p)).collect();
            DataType::Struct(fields.into())
        }

        2 | 3 => DataType::List(Arc::new(random_field(rng, item_name, d, p))),
        4 => DataType::LargeList(Arc::new(random_field(rng, item_name, d, p))),
        5 | 6 => {
            let size = [0, 1, 2, 3][rng.random_range(0..4)];
            DataType::FixedSizeList(Arc::new(random_field(rng, item_name, d, p)), size)
        }

        _ => {
            let (e, k, v) = [
                ("entries", "keys", "values"),
                ("key_value", "key", "value"),
                ("kv", "k", "v"),
            ][rng.random_range(0..3)];
            let key_types = [DataType::Utf8, DataType::Int32, DataType::Int64];
            let key = key_types[rng.random_range(0..key_types.len())].clone();
            let value = random_field(rng, v, d, p);
            let entries = Field::new(
                e,
                DataType::Struct(vec![Field::new(k, key, false), value].into()),
                false,
            );

            DataType::Map(Arc::new(entries), rng.random_bool(0.3))
        }
    }
}

pub struct Gen<'a> {
    pub rng: StdRng,
    pub p: &'a Params,
    /// Put nulls in non-nullable fields at reached positions (a lying schema).
    pub lie: bool,
    pub lied: bool,
}

fn bits_to_nulls(bits: &[bool]) -> Option<NullBuffer> {
    if bits.iter().all(|b| *b) && !bits.is_empty() {
        // sometimes keep an all-valid null buffer
        return None;
    }
    Some(NullBuffer::new(BooleanBuffer::from(bits.to_vec())))
}

impl<'a> Gen<'a> {
    pub fn new(seed: u64, p: &'a Params) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            p,
            lie: false,
            lied: false,
        }
    }

    /// Validity of `reach.len()` slots of a field: nulls anywhere if
    /// nullable, else only at unreached slots (or anywhere when lying).
    fn validity(&mut self, reach: &[bool], nullable: bool, can_mask: &[bool]) -> Option<Vec<bool>> {
        let mode = self.rng.random_range(0..6);

        if mode == 0 {
            return None;
        }

        let mut any_null = false;
        let null_p = self.p.null_p * [0.0, 0.2, 1.0, 3.0, 1.0, 1.0][mode];
        let null_p = null_p.min(1.0);
        let v: Vec<bool> = reach
            .iter()
            .zip(can_mask)
            .map(|(&_r, &m)| {
                let null = if nullable {
                    self.rng.random_bool(null_p)
                } else if m {
                    self.rng.random_bool(0.5)
                } else {
                    false
                };

                any_null |= null;
                !null
            })
            .collect();

        if !any_null && self.rng.random_bool(0.5) {
            return None;
        }

        Some(v)
    }

    /// An array of `field`'s type with `reach.len()` slots.
    /// `can_mask`: whether nulls in a non-nullable field are legal at unreached
    /// slots (struct and fixed-size list children).
    pub fn array(&mut self, field: &Field, reach: &[bool], can_mask: &[bool]) -> ArrayRef {
        let len = reach.len();

        if self.rng.random_bool(self.p.slice_p) {
            let pre = self.rng.random_range(0..4);
            let post = self.rng.random_range(0..4);
            let mut full = vec![false; pre];
            full.extend_from_slice(reach);
            full.extend(std::iter::repeat_n(false, post));

            // Padding is sliced away, so it may hold nulls in any field
            let mut mask = vec![true; pre];
            mask.extend_from_slice(can_mask);
            mask.extend(std::iter::repeat_n(true, post));
            let a = self.build(field, &full, &mask, pre, len);

            match self.rng.random_range(0..2) {
                0 => a.slice(pre, len),
                _ => make_array(a.to_data().slice(pre, len)),
            }
        } else {
            self.build(field, reach, can_mask, 0, len)
        }
    }

    fn build(
        &mut self,
        field: &Field,
        reach: &[bool],
        can_mask: &[bool],
        pre: usize,
        len: usize,
    ) -> ArrayRef {
        let n = reach.len();
        let nullable = field.is_nullable();

        // Padding outside pre..pre+len never nulls a non-nullable field
        // whose parent cannot mask it.
        let validity = self.validity(reach, nullable, can_mask);
        let _ = (pre, len);
        let dt = field.data_type().clone();

        match &dt {
            DataType::Struct(fields) => {
                let valid = validity.clone().unwrap_or_else(|| vec![true; n]);
                let child_reach: Vec<bool> =
                    reach.iter().zip(&valid).map(|(r, v)| *r && *v).collect();
                let child_mask: Vec<bool> = valid.iter().map(|v| !v).collect();
                let children: Vec<ArrayData> = fields
                    .iter()
                    .map(|f| self.array(f, &child_reach, &child_mask).to_data())
                    .collect();

                let b = ArrayDataBuilder::new(dt.clone())
                    .len(n)
                    .nulls(validity.as_deref().and_then(bits_to_nulls))
                    .child_data(children);

                make_array(b.build().expect("struct"))
            }
            DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
                let valid = validity.clone().unwrap_or_else(|| vec![true; n]);
                let gaps = self.rng.random_bool(self.p.gap_p);
                let mut lens = Vec::with_capacity(n);
                for &is_valid in valid.iter().take(n) {
                    let l = if !is_valid {
                        if gaps && self.rng.random_bool(0.5) {
                            self.rng.random_range(1..4)
                        } else {
                            0
                        }
                    } else if self.rng.random_bool(self.p.long_p) {
                        self.rng.random_range(0..=self.p.long_len)
                    } else {
                        self.rng.random_range(0..=self.p.max_len)
                    };

                    lens.push(l);
                }

                // Unreached list slots may hold anything
                for i in 0..n {
                    if !reach[i] && valid[i] && gaps && self.rng.random_bool(0.3) {
                        lens[i] = self.rng.random_range(0..4);
                    }
                }

                let lead = if gaps { self.rng.random_range(0..4) } else { 0 };
                let trail = if gaps { self.rng.random_range(0..4) } else { 0 };
                let mut child_reach = vec![false; lead];
                for i in 0..n {
                    child_reach.extend(std::iter::repeat_n(reach[i] && valid[i], lens[i]));
                }

                child_reach.extend(std::iter::repeat_n(false, trail));

                // List children cannot mask nulls: arrow requires none at all
                let values = self.array(child, &child_reach, &vec![false; child_reach.len()]);
                let mut offsets = vec![lead];
                for l in &lens {
                    offsets.push(offsets.last().unwrap() + l);
                }

                let offsets_buf = match &dt {
                    DataType::LargeList(_) => {
                        Buffer::from_vec(offsets.iter().map(|&o| o as i64).collect::<Vec<_>>())
                    }
                    _ => Buffer::from_vec(offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()),
                };

                let b = ArrayDataBuilder::new(dt.clone())
                    .len(n)
                    .nulls(validity.as_deref().and_then(bits_to_nulls))
                    .add_buffer(offsets_buf)
                    .child_data(vec![values.to_data()]);

                make_array(b.build().expect("list"))
            }
            DataType::FixedSizeList(child, size) => {
                let size = *size as usize;
                let valid = validity.clone().unwrap_or_else(|| vec![true; n]);
                let child_reach: Vec<bool> = (0..n * size)
                    .map(|i| reach[i / size] && valid[i / size])
                    .collect();

                let child_mask: Vec<bool> = (0..n * size).map(|i| !valid[i / size]).collect();
                let values = self.array(child, &child_reach, &child_mask);
                let b = ArrayDataBuilder::new(dt.clone())
                    .len(n)
                    .nulls(validity.as_deref().and_then(bits_to_nulls))
                    .child_data(vec![values.to_data()]);

                make_array(b.build().expect("fsl"))
            }
            _ => self.leaf_len(&dt, validity.as_deref(), n),
        }
    }

    fn id(&mut self) -> u64 {
        self.rng.random_range(0..self.p.cardinality.max(1))
    }

    fn string(&mut self) -> String {
        let id = self.id();
        let chars = ['a', 'é', '€', '😀', 'z', '\0'];
        let len = (id % 23) as usize;
        let mut s = format!("{id:x}");
        for i in 0..len {
            s.push(chars[(id as usize + i) % chars.len()]);
        }

        s
    }
}

impl Gen<'_> {
    /// Leaf of `n` values; nulls from `validity` (None: no null buffer).
    pub fn leaf_len(&mut self, dt: &DataType, validity: Option<&[bool]>, n: usize) -> ArrayRef {
        let valid = |i: usize| validity.is_none_or(|v| v[i]);

        // Build with a few extra leading slots and slice, for offsets.
        let pre = if self.rng.random_bool(0.3) {
            self.rng.random_range(1..9)
        } else {
            0
        };

        let total = n + pre;
        let ok = |i: usize| i < pre || valid(i - pre);
        let a: ArrayRef = match dt {
            DataType::Int32 => Arc::new(Int32Array::from_iter(
                (0..total).map(|i| ok(i).then(|| self.id() as i32 - 20)),
            )),
            DataType::Int64 => Arc::new(Int64Array::from_iter(
                (0..total).map(|i| ok(i).then(|| (self.id() as i64 - 20) * 1_000_000_007)),
            )),
            DataType::Int8 => Arc::new(Int8Array::from_iter(
                (0..total).map(|i| ok(i).then(|| self.id() as i8)),
            )),
            DataType::UInt64 => Arc::new(UInt64Array::from_iter(
                (0..total).map(|i| ok(i).then(|| u64::MAX - self.id())),
            )),
            DataType::Date32 => Arc::new(Date32Array::from_iter(
                (0..total).map(|i| ok(i).then(|| self.id() as i32)),
            )),
            DataType::Timestamp(TimeUnit::Microsecond, None) => {
                Arc::new(TimestampMicrosecondArray::from_iter(
                    (0..total).map(|i| ok(i).then(|| self.id() as i64 * 1000)),
                ))
            }
            DataType::Boolean => Arc::new(BooleanArray::from_iter(
                (0..total).map(|i| ok(i).then(|| self.id().is_multiple_of(3))),
            )),
            DataType::Float32 => Arc::new(Float32Array::from_iter((0..total).map(|i| {
                ok(i).then(|| match self.id() % 7 {
                    0 if std::env::var_os("PAR1_RAW_STRUCTS").is_none() => f32::NAN,
                    1 => -0.0,
                    2 => 0.0,
                    k => k as f32 * 1.5 - 4.0,
                })
            }))),
            DataType::Float64 => Arc::new(Float64Array::from_iter((0..total).map(|i| {
                ok(i).then(|| match self.id() % 9 {
                    0 if std::env::var_os("PAR1_RAW_STRUCTS").is_none() => f64::NAN,
                    1 => -0.0,
                    k => k as f64 - 4.5,
                })
            }))),
            DataType::Float16 => Arc::new(Float16Array::from_iter((0..total).map(|i| {
                ok(i).then(|| {
                    <Float16Type as ArrowPrimitiveType>::Native::from_f32(
                        (self.id() % 13) as f32 - 6.0,
                    )
                })
            }))),
            DataType::Decimal128(p, s) => Arc::new(
                Decimal128Array::from_iter(
                    (0..total).map(|i| ok(i).then(|| (self.id() as i128 - 25) * 1_000_000_000_000)),
                )
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            ),
            DataType::Decimal64(p, s) => Arc::new(
                Decimal64Array::from_iter(
                    (0..total).map(|i| ok(i).then(|| (self.id() as i64 - 25) * 1000)),
                )
                .with_precision_and_scale(*p, *s)
                .unwrap(),
            ),
            DataType::FixedSizeBinary(w) => {
                let w = *w as usize;
                let vals: Vec<Option<Vec<u8>>> = (0..total)
                    .map(|i| {
                        ok(i).then(|| {
                            let id = self.id();
                            (0..w).map(|k| (id >> (k * 3)) as u8 ^ 0x80).collect()
                        })
                    })
                    .collect();

                Arc::new(
                    FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                        vals.into_iter(),
                        w as i32,
                    )
                    .unwrap(),
                )
            }
            DataType::Utf8 => Arc::new(StringArray::from_iter(
                (0..total).map(|i| ok(i).then(|| self.string())),
            )),
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from_iter(
                (0..total).map(|i| ok(i).then(|| self.string())),
            )),
            DataType::LargeBinary => Arc::new(LargeBinaryArray::from_iter(
                (0..total).map(|i| ok(i).then(|| self.string().into_bytes())),
            )),
            DataType::Utf8View => {
                let mut b = StringViewBuilder::new().with_fixed_block_size(64);
                for i in 0..total {
                    if ok(i) {
                        let s = self.string();
                        b.append_value(s);
                    } else {
                        b.append_null();
                    }
                }

                Arc::new(b.finish())
            }
            DataType::BinaryView => {
                let mut b = BinaryViewBuilder::new().with_fixed_block_size(48);
                for i in 0..total {
                    if ok(i) {
                        let s = self.string();
                        b.append_value(s.as_bytes());
                    } else {
                        b.append_null();
                    }
                }

                Arc::new(b.finish())
            }
            d => panic!("leaf {d}"),
        };

        let a = a.slice(pre, n);

        // Drop the null buffer when there is no validity
        if validity.is_none() && a.null_count() == 0 && a.nulls().is_some() {
            let d = a.into_data().into_builder().nulls(None).build().unwrap();
            return make_array(d);
        }

        a
    }
}
