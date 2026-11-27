//! Random nested Arrow types and arrays: structs, lists of every kind and
//! maps, nested in any order, with the corners of their layout: null
//! structs over valid children, null lists spanning child slots, child
//! slots no list refers to, empty lists, sliced arrays and long lists.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use rand::RngExt;
use rand::rngs::StdRng;

use super::pick;

/// Makes the leaf arrays: `(rng, data_type, len, nullable)`. A non-nullable
/// leaf must have no nulls.
pub type LeafGen<'a> = dyn FnMut(&mut StdRng, &DataType, usize, bool) -> ArrayRef + 'a;

/// How the lists of a generated array are shaped.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Probability of a null where nulls are allowed, or a pattern if
    /// `None`.
    pub null_density: Option<f64>,
    /// Longest regular list.
    pub max_len: usize,
    /// Probability of a list of up to `long_len` elements.
    pub long: f64,
    pub long_len: usize,
    /// Probability of a null list spanning child slots, and of child slots
    /// before and after the lists.
    pub gaps: f64,
    /// Probability of slicing an array out of a longer one.
    pub slice: f64,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            null_density: None,
            max_len: 5,
            long: 0.01,
            long_len: 300,
            gaps: 0.3,
            slice: 0.3,
        }
    }
}

/// A random nested type of at most `depth` nesting levels, with leaves from
/// `leaves`.
pub fn random_type(rng: &mut StdRng, depth: usize, leaves: &[DataType]) -> DataType {
    let leaf = |rng: &mut StdRng| leaves[rng.random_range(0..leaves.len())].clone();
    let child = |rng: &mut StdRng| {
        if depth > 1 && rng.random_bool(0.5) {
            random_type(rng, depth - 1, leaves)
        } else {
            leaf(rng)
        }
    };

    let nullable = |rng: &mut StdRng| rng.random_bool(0.6);

    match rng.random_range(0..6) {
        0 | 1 => {
            let n = rng.random_range(1..4);
            let fields: Vec<Field> = (0..n)
                .map(|i| Field::new(format!("f{i}"), child(rng), nullable(rng)))
                .collect();
            DataType::Struct(fields.into())
        }
        2 => DataType::List(Arc::new(Field::new_list_field(child(rng), nullable(rng)))),
        3 => DataType::LargeList(Arc::new(Field::new_list_field(child(rng), nullable(rng)))),
        4 => DataType::FixedSizeList(
            Arc::new(Field::new_list_field(child(rng), nullable(rng))),
            pick(rng, &[0, 1, 2, 3, 5]),
        ),
        _ => {
            let key = leaf(rng);
            let entries = Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("keys", key, false),
                        Field::new("values", child(rng), nullable(rng)),
                    ]
                    .into(),
                ),
                false,
            );

            DataType::Map(Arc::new(entries), false)
        }
    }
}

/// Validity of `len` slots, of some pattern, or `None` if `nullable` is
/// false.
fn validity(rng: &mut StdRng, len: usize, nullable: bool, shape: &Shape) -> Option<NullBuffer> {
    if !nullable {
        return None;
    }

    let bits: Vec<bool> = match shape.null_density {
        Some(d) => (0..len).map(|_| !rng.random_bool(d)).collect(),
        None => match rng.random_range(0..6) {
            0 => return None,
            1 => vec![true; len],
            2 => vec![false; len],
            3 => {
                let mut v = Vec::with_capacity(len);
                while v.len() < len {
                    let b = rng.random_bool(0.5);
                    v.extend(std::iter::repeat_n(b, rng.random_range(1..100)));
                }

                v.truncate(len);
                v
            }

            _ => {
                let d = pick(rng, &[0.05, 0.3, 0.9]);
                (0..len).map(|_| !rng.random_bool(d)).collect()
            }
        },
    };

    Some(NullBuffer::from(bits))
}

/// `array` with nulls added wherever `nulls` is null.
fn masked(array: ArrayRef, nulls: &NullBuffer) -> ArrayRef {
    let combined = NullBuffer::union(array.nulls(), Some(nulls));
    let data = array.into_data().into_builder().nulls(combined);
    make_array(data.build().unwrap())
}

/// A random array of `field`'s type, `len` long.
pub fn random_array(
    rng: &mut StdRng,
    field: &Field,
    len: usize,
    shape: &Shape,
    leaf: &mut LeafGen<'_>,
) -> ArrayRef {
    let (pre, post) = if rng.random_bool(shape.slice) {
        (rng.random_range(0..5), rng.random_range(0..5))
    } else {
        (0, 0)
    };

    let full = build(rng, field, pre + len + post, shape, leaf);
    full.slice(pre, len)
}

fn build(
    rng: &mut StdRng,
    field: &Field,
    len: usize,
    shape: &Shape,
    leaf: &mut LeafGen<'_>,
) -> ArrayRef {
    let nullable = field.is_nullable();

    match field.data_type() {
        DataType::Struct(fields) => {
            let nulls = validity(rng, len, nullable, shape);
            let columns: Vec<ArrayRef> = fields
                .iter()
                .map(|f| {
                    let child = random_array(rng, f, len, shape, leaf);

                    match &nulls {
                        // Nulls of a required child under null structs
                        Some(n) if !f.is_nullable() && rng.random_bool(0.3) => masked(child, n),
                        _ => child,
                    }
                })
                .collect();

            Arc::new(StructArray::new(fields.clone(), columns, nulls))
        }
        DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
            let nulls = validity(rng, len, nullable, shape);
            let gaps = rng.random_bool(shape.gaps);
            let mut lens = Vec::with_capacity(len);
            for i in 0..len {
                let null = nulls.as_ref().is_some_and(|n| n.is_null(i));
                let l = if null {
                    if gaps && rng.random_bool(0.5) {
                        rng.random_range(1..4)
                    } else {
                        0
                    }
                } else if rng.random_bool(shape.long) {
                    rng.random_range(0..=shape.long_len)
                } else {
                    rng.random_range(0..=shape.max_len)
                };

                lens.push(l);
            }

            let lead = if gaps { rng.random_range(0..4) } else { 0 };
            let trail = if gaps { rng.random_range(0..4) } else { 0 };
            let total: usize = lens.iter().sum::<usize>() + lead + trail;
            let values = random_array(rng, child, total, shape, leaf);
            let mut offsets = Vec::with_capacity(len + 1);
            let mut at = lead;
            offsets.push(at);

            for l in &lens {
                at += l;
                offsets.push(at);
            }

            match field.data_type() {
                DataType::List(_) => {
                    let offsets = offsets.iter().map(|&o| o as i32).collect::<Vec<_>>();
                    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    Arc::new(ListArray::new(Arc::clone(child), offsets, values, nulls))
                }
                DataType::LargeList(_) => {
                    let offsets = offsets.iter().map(|&o| o as i64).collect::<Vec<_>>();
                    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    Arc::new(LargeListArray::new(
                        Arc::clone(child),
                        offsets,
                        values,
                        nulls,
                    ))
                }
                _ => {
                    let offsets = offsets.iter().map(|&o| o as i32).collect::<Vec<_>>();
                    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                    let entries = values.as_struct().clone();

                    Arc::new(MapArray::new(
                        Arc::clone(child),
                        offsets,
                        entries,
                        nulls,
                        false,
                    ))
                }
            }
        }
        DataType::FixedSizeList(child, size) => {
            let nulls = validity(rng, len, nullable, shape);
            let values = random_array(rng, child, len * *size as usize, shape, leaf);

            Arc::new(
                FixedSizeListArray::try_new_with_length(
                    Arc::clone(child),
                    *size,
                    values,
                    nulls,
                    len,
                )
                .unwrap(),
            )
        }
        dt => leaf(rng, dt, len, nullable),
    }
}
