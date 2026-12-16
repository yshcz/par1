//! Deterministic pseudo-random Arrow schema generator shared across schema tests.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, TimeUnit as ArrowTimeUnit};
use par1_ir::schema::PARQUET_FIELD_ID_META_KEY;

/// A xorshift generator so generated schemas are repeatable across runs.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub(crate) fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    pub(crate) fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn decimal_types() -> Vec<DataType> {
    let mut types = Vec::new();
    for precision in 0..=80_u8 {
        for scale in [0, (precision / 2) as i8, precision as i8, -1] {
            if precision <= 9 {
                types.push(DataType::Decimal32(precision, scale));
            }
            if precision <= 18 {
                types.push(DataType::Decimal64(precision, scale));
            }
            if precision <= 38 {
                types.push(DataType::Decimal128(precision, scale));
            }
            types.push(DataType::Decimal256(precision, scale));
        }
    }
    types.push(DataType::Decimal128(10, 11));
    types.push(DataType::Decimal256(u8::MAX, 0));
    types
}

/// Every type without children that `parquet` converts (or rejects) without
/// panicking.
pub(crate) fn leaf_types() -> Vec<DataType> {
    use ArrowTimeUnit::*;
    let mut types = vec![
        DataType::Null,
        DataType::Boolean,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float16,
        DataType::Float32,
        DataType::Float64,
        DataType::Date32,
        DataType::Date64,
        DataType::Time32(Second),
        DataType::Time32(Millisecond),
        DataType::Time64(Microsecond),
        DataType::Time64(Nanosecond),
        DataType::Interval(IntervalUnit::YearMonth),
        DataType::Interval(IntervalUnit::DayTime),
        DataType::Interval(IntervalUnit::MonthDayNano),
        DataType::Binary,
        DataType::LargeBinary,
        DataType::BinaryView,
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Utf8View,
        DataType::FixedSizeBinary(0),
        DataType::FixedSizeBinary(1),
        DataType::FixedSizeBinary(2),
        DataType::FixedSizeBinary(12),
        DataType::FixedSizeBinary(16),
        DataType::FixedSizeBinary(1000),
        DataType::FixedSizeBinary(-1),
    ];
    for unit in [Second, Millisecond, Microsecond, Nanosecond] {
        types.push(DataType::Duration(unit));
        for tz in [None, Some(""), Some("UTC"), Some("+01:00")] {
            types.push(DataType::Timestamp(unit, tz.map(Into::into)));
        }
    }
    types.extend(decimal_types());
    types
}

const NAMES: [&str; 9] = [
    "a",
    "item",
    "element",
    "list",
    "key",
    "value",
    "entries",
    "key_value",
    "",
];

fn random_metadata(rng: &mut Rng) -> HashMap<String, String> {
    let mut metadata = HashMap::new();
    if rng.one_in(3) {
        let id = rng.pick(&["0", "7", "-3", "2147483647", "2147483648", "x", " 1"]);
        metadata.insert(PARQUET_FIELD_ID_META_KEY.to_string(), (*id).to_string());
    }
    if rng.one_in(4) {
        metadata.insert("adjusted_to_utc".to_string(), String::new());
    }
    if rng.one_in(6) {
        metadata.insert("other".to_string(), "x".to_string());
    }
    metadata
}

fn random_field(rng: &mut Rng, depth: usize, leaves: &[DataType]) -> Field {
    let name = *rng.pick(&NAMES);
    let data_type = random_type(rng, depth, leaves);
    Field::new(name, data_type, rng.one_in(2)).with_metadata(random_metadata(rng))
}

fn random_key(rng: &mut Rng) -> DataType {
    rng.pick(&[
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt8,
        DataType::UInt16,
        DataType::UInt32,
        DataType::UInt64,
    ])
    .clone()
}

fn random_run_ends(rng: &mut Rng) -> Arc<Field> {
    let data_type = rng
        .pick(&[DataType::Int16, DataType::Int32, DataType::Int64])
        .clone();
    Arc::new(Field::new("run_ends", data_type, false))
}

fn random_type(rng: &mut Rng, depth: usize, leaves: &[DataType]) -> DataType {
    if depth == 0 || rng.one_in(4) {
        let leaf = rng.pick(leaves).clone();
        return match rng.below(8) {
            0 => DataType::Dictionary(Box::new(random_key(rng)), Box::new(leaf)),
            1 => DataType::RunEndEncoded(
                random_run_ends(rng),
                Arc::new(Field::new("values", leaf, rng.one_in(2))),
            ),
            _ => leaf,
        };
    }
    let child = |rng: &mut Rng| Arc::new(random_field(rng, depth - 1, leaves));
    match rng.below(11) {
        0 | 1 => {
            let n = if rng.one_in(40) { 0 } else { 1 + rng.below(3) };
            DataType::Struct((0..n).map(|_| child(rng)).collect::<Fields>())
        }
        2 => DataType::List(child(rng)),
        3 => DataType::LargeList(child(rng)),
        4 => DataType::ListView(child(rng)),
        5 => DataType::LargeListView(child(rng)),
        6 => DataType::FixedSizeList(child(rng), 1 + rng.below(3) as i32),
        7 | 8 => {
            let key_name = *rng.pick(&["key", "keys", "k"]);
            let key_type = match rng.below(4) {
                0 => DataType::Dictionary(Box::new(random_key(rng)), Box::new(DataType::Utf8)),
                1 => DataType::RunEndEncoded(
                    random_run_ends(rng),
                    Arc::new(Field::new("values", DataType::Int32, rng.one_in(4))),
                ),
                _ => rng.pick(leaves).clone(),
            };
            let key =
                Field::new(key_name, key_type, rng.one_in(10)).with_metadata(random_metadata(rng));
            let mut value = random_field(rng, depth - 1, leaves);
            if rng.one_in(2) {
                value = value.with_name("value");
            }
            let entries_name = *rng.pick(&["entries", "key_value", "kv"]);
            let entries = Field::new(
                entries_name,
                DataType::Struct(Fields::from(vec![key, value])),
                rng.one_in(4),
            );
            DataType::Map(Arc::new(entries), rng.one_in(2))
        }
        9 => DataType::Dictionary(
            Box::new(random_key(rng)),
            Box::new(random_type(rng, depth - 1, leaves)),
        ),
        _ => DataType::RunEndEncoded(
            random_run_ends(rng),
            Arc::new(random_field(rng, depth - 1, leaves).with_name("values")),
        ),
    }
}

pub(crate) fn random_schema(rng: &mut Rng, leaves: &[DataType]) -> Schema {
    let n = rng.below(5);
    let depth = rng.below(5);
    let fields: Vec<Field> = (0..n).map(|_| random_field(rng, depth, leaves)).collect();
    let mut metadata = HashMap::new();
    if rng.one_in(3) {
        metadata.insert("schema_key".to_string(), "schema_value".to_string());
        metadata.insert("other_key".to_string(), String::new());
    }
    Schema::new_with_metadata(fields, metadata)
}
