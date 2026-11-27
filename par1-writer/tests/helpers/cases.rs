//! Inputs shared by the tests: one-column schemas and batches, batch splits,
//! and the dictionary scenarios.

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rand::rngs::StdRng;

use super::flba::{drawn_ids, flba_array};
use super::{byte_array, numeric_array};

/// A buffer whose allocation holds exactly the bytes of `v`, so that reads
/// past its end leave the allocation.
pub fn exact(v: Vec<u8>) -> arrow::buffer::Buffer {
    arrow::buffer::Buffer::from_vec(v.into_boxed_slice().into_vec())
}

/// One of `choices`, drawn uniformly.
pub fn pick<T: Copy>(rng: &mut StdRng, choices: &[T]) -> T {
    use rand::RngExt;
    choices[rng.random_range(0..choices.len())]
}

pub fn zstd(level: i32) -> Compression {
    Compression::ZSTD(ZstdLevel::try_new(level).unwrap())
}

pub fn gzip(level: u32) -> Compression {
    Compression::GZIP(GzipLevel::try_new(level).unwrap())
}

pub fn brotli(level: u32) -> Compression {
    Compression::BROTLI(BrotliLevel::try_new(level).unwrap())
}

/// The schema of one column `c` of `data_type`.
pub fn schema_of(data_type: &DataType, nullable: bool) -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "c",
        data_type.clone(),
        nullable,
    )]))
}

/// A batch of `schema`, which has the one column `column`.
pub fn batch(schema: &SchemaRef, column: ArrayRef) -> RecordBatch {
    batch_of(schema, vec![column])
}

pub fn batch_of(schema: &SchemaRef, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
}

/// A batch of the one column `name`, nullable if `column` has nulls.
pub fn single(name: &str, column: ArrayRef) -> RecordBatch {
    let nullable = column.null_count() > 0;
    let schema = Schema::new(vec![Field::new(name, column.data_type().clone(), nullable)]);
    RecordBatch::try_new(Arc::new(schema), vec![column]).unwrap()
}

/// `batch` split into batches of the lengths in `lens`, repeated.
pub fn split_lens(batch: &RecordBatch, lens: &[usize]) -> Vec<RecordBatch> {
    let mut out = vec![];
    let mut offset = 0;
    for len in lens.iter().cycle() {
        if offset >= batch.num_rows() {
            break;
        }

        let len = (*len).min(batch.num_rows() - offset);
        out.push(batch.slice(offset, len));
        offset += len;
    }

    out
}

/// The value of `data_type` for each id; distinct ids give distinct values
/// where the type has enough of them.
pub fn array_of(data_type: &DataType, ids: &[Option<u64>]) -> ArrayRef {
    use DataType::*;

    match data_type {
        Boolean => Arc::new(
            ids.iter()
                .map(|id| id.map(|id| id % 3 == 1))
                .collect::<BooleanArray>(),
        ),
        FixedSizeBinary(_) | Decimal128(19.., _) | Decimal256(19.., _) | Float16 | Interval(_) => {
            flba_array(data_type, ids)
        }
        Utf8 | LargeUtf8 | Utf8View | Binary | LargeBinary | BinaryView => {
            let values: Vec<Option<Vec<u8>>> = ids
                .iter()
                .map(|id| id.map(|id| format!("value-{:x}-{}", id % 1000, id).into_bytes()))
                .collect();
            byte_array(data_type, &values)
        }
        _ => {
            // Small enough for every conversion, such as Date64's
            let values: Vec<Option<i64>> = ids
                .iter()
                .map(|id| id.map(|id| (id & 0xFFFF_FFFF) as i64))
                .collect();

            numeric_array(data_type, &values)
        }
    }
}

/// What a chunk does with its dictionary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scenario {
    Kept,
    /// Distinct values: abandoned before the first page.
    Abandoned,
    /// Each value 4 times, with a small dictionary page limit.
    Fallback,
    Disabled,
    /// One PLAIN page per chunk, which both writers encode alike.
    SinglePage,
}

/// The scenarios of a dictionary that is used.
pub const DICTIONARY_SCENARIOS: [Scenario; 4] = [
    Scenario::Kept,
    Scenario::Abandoned,
    Scenario::Fallback,
    Scenario::Disabled,
];

impl Scenario {
    /// The ids of the values of a chunk of this scenario (see [`array_of`]),
    /// with the writer properties.
    pub fn input(self, nullable: bool, rng: &mut StdRng) -> (Vec<Option<u64>>, WriterProperties) {
        let null_density = if nullable { 0.2 } else { 0.0 };
        let valid = |i: u64| !nullable || i % 5 != 2;
        let builder = WriterProperties::builder();

        match self {
            Self::Kept | Self::Disabled => (
                drawn_ids(8000, null_density, 50, rng),
                builder
                    .set_dictionary_enabled(self == Self::Kept)
                    .set_data_page_row_count_limit(2000)
                    .build(),
            ),
            Self::Abandoned => (
                (0..20_000)
                    .map(|i| valid(i).then_some(i * 7919 % 60_000))
                    .collect(),
                builder.build(),
            ),
            Self::Fallback => (
                (0..6000).map(|i| valid(i).then_some(i / 4)).collect(),
                builder
                    .set_dictionary_page_size_limit(400)
                    .set_data_page_row_count_limit(1000)
                    .build(),
            ),
            Self::SinglePage => (
                drawn_ids(3000, null_density, 200, rng),
                builder
                    .set_dictionary_enabled(false)
                    .set_encoding(Encoding::PLAIN)
                    .build(),
            ),
        }
    }
}
