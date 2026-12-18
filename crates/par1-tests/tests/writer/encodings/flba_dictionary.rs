//! Dictionary encoding of `FIXED_LEN_BYTE_ARRAY` columns against a model:
//! fixed-size binary of every width up to 17 and some longer, decimals of
//! every `Decimal128` precision stored so (19 to 38) and some `Decimal256` ones (with values past
//! their precision, which are stored truncated, so that distinct values can
//! share their stored bytes), intervals and `Float16`. Columns of few to
//! many distinct values, in random or sorted order, with and without nulls,
//! are written with the dictionary kept, falling back to PLAIN within the
//! chunk and disabled, in pages of 1 to 20,000 rows. Each file must hold the
//! input values; its dictionary page the distinct stored values of the
//! dictionary-encoded pages in first-occurrence order; and its page header
//! statistics, column index (with its boundary order) and chunk statistics
//! the exact min, max and null count of the stored values of each page and
//! of the chunk.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::rng;
use par1_arrow::writer::{DataPageVersion, Encoding as NativeEncoding, WriteOptions};
use parquet::basic::{BoundaryOrder, Encoding};
use parquet::column::page::Page;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::statistics::Statistics;
use rand::RngExt;
use rand::rngs::StdRng;

/// How the stored values are ordered.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Order {
    Unsigned,
    Signed,
    /// Not modelled here: `Float16`, and intervals, which have no order.
    Other,
}

fn decimal_width(precision: u8) -> usize {
    (((10.0_f64.powi(precision as i32) + 1.0).log2() + 1.0) / 8.0).ceil() as usize
}

fn types() -> Vec<DataType> {
    use DataType::*;

    let mut types: Vec<DataType> = (1..=17).chain([20, 32, 40]).map(FixedSizeBinary).collect();
    types.extend((19..=38).map(|p| Decimal128(p, (p / 3) as i8)));
    types.extend([19, 30, 36, 38, 39, 50, 76].map(|p| Decimal256(p, 0)));
    types.extend([
        Float16,
        Interval(IntervalUnit::YearMonth),
        Interval(IntervalUnit::DayTime),
    ]);
    types
}

fn width_and_order(data_type: &DataType) -> (usize, Order) {
    match data_type {
        DataType::FixedSizeBinary(n) => (*n as usize, Order::Unsigned),
        DataType::Decimal128(p, _) | DataType::Decimal256(p, _) => {
            (decimal_width(*p), Order::Signed)
        }
        DataType::Float16 => (2, Order::Other),
        _ => (12, Order::Other),
    }
}

/// A random `i128` that is often an extreme, at most `bound` in magnitude,
/// or one of those plus a multiple of `2^(8 * width)`, which has the same
/// truncated bytes.
fn decimal(rng: &mut StdRng, bound: i128, width: usize) -> i128 {
    let v = match rng.random_range(0..8) {
        0 => [i128::MIN, i128::MAX, bound, -bound, 0, -1, 1][rng.random_range(0..7)],
        1 => rng.random(),
        2 => rng.random_range(-1000..1000),
        _ => rng.random_range(-bound..=bound),
    };

    if width < 16 && rng.random_bool(0.2) {
        v.wrapping_add(rng.random_range(-3i128..=3) << (8 * width))
    } else {
        v
    }
}

/// `n` values of `data_type`, not necessarily distinct.
fn pool(data_type: &DataType, n: usize, rng: &mut StdRng) -> ArrayRef {
    let (width, _) = width_and_order(data_type);

    match data_type {
        DataType::FixedSizeBinary(w) => {
            let values: Vec<Vec<u8>> = (0..n)
                .map(|_| {
                    let alphabet = rng.random_bool(0.5);
                    (0..*w)
                        .map(|_| match alphabet {
                            true => [0, 0x7F, 0x80, 0xFF][rng.random_range(0..4)],
                            false => rng.random(),
                        })
                        .collect()
                })
                .collect();
            Arc::new(FixedSizeBinaryArray::try_from_iter(values.iter()).unwrap())
        }
        DataType::Decimal128(p, s) => {
            let bound = 10i128.pow(*p as u32) - 1;
            let values: Decimal128Array = (0..n).map(|_| decimal(rng, bound, width)).collect();
            Arc::new(values.with_precision_and_scale(*p, *s).unwrap())
        }
        DataType::Decimal256(p, s) => {
            let bound = 10i128.pow((*p).min(38) as u32) - 1;
            let values: Decimal256Array = (0..n)
                .map(|_| match rng.random_range(0..6) {
                    0 => [i256::MIN, i256::MAX][rng.random_range(0..2)],
                    1 => i256::from_parts(rng.random(), rng.random()),
                    _ => {
                        let v = i256::from_i128(decimal(rng, bound, width.min(16)));
                        let shift = rng.random_range(0..=width.saturating_sub(16) as u32 * 8);
                        v.wrapping_mul(i256::from_i128(1 << shift.min(100)))
                    }
                })
                .collect();
            Arc::new(values.with_precision_and_scale(*p, *s).unwrap())
        }
        DataType::Float16 => {
            let bits = [
                0x7E00u16, 0xFE00, 0x0000, 0x8000, 0x7C00, 0xFC00, 0x7C01, 0x3C00,
            ];
            Arc::new(Float16Array::from_iter_values((0..n).map(|_| {
                let b = match rng.random_bool(0.3) {
                    true => bits[rng.random_range(0..bits.len())],
                    false => rng.random(),
                };
                <Float16Type as ArrowPrimitiveType>::Native::from_bits(b)
            })))
        }
        DataType::Interval(IntervalUnit::YearMonth) => Arc::new(
            IntervalYearMonthArray::from_iter_values((0..n).map(|_| rng.random_range(-50..50))),
        ),
        DataType::Interval(IntervalUnit::DayTime) => {
            Arc::new(IntervalDayTimeArray::from_iter_values((0..n).map(|_| {
                IntervalDayTime::new(rng.random_range(-5..5), rng.random())
            })))
        }
        d => panic!("not a fixed-length type: {d}"),
    }
}

/// The stored bytes of each value of `array`, `width` bytes each.
fn stored(array: &dyn Array, width: usize) -> Vec<Option<Vec<u8>>> {
    (0..array.len())
        .map(|i| {
            array.is_valid(i).then(|| match array.data_type() {
                DataType::FixedSizeBinary(_) => array.as_fixed_size_binary().value(i).to_vec(),
                DataType::Decimal128(..) => {
                    let v = array.as_primitive::<Decimal128Type>().value(i);
                    v.to_be_bytes()[16 - width..].to_vec()
                }
                DataType::Decimal256(..) => {
                    let v = array.as_primitive::<Decimal256Type>().value(i);
                    v.to_be_bytes()[32 - width..].to_vec()
                }
                DataType::Float16 => {
                    let v = array.as_primitive::<Float16Type>().value(i);
                    v.to_le_bytes().to_vec()
                }
                DataType::Interval(IntervalUnit::YearMonth) => {
                    let v = array.as_primitive::<IntervalYearMonthType>().value(i);
                    let mut b = vec![0; 12];
                    b[..4].copy_from_slice(&v.to_le_bytes());
                    b
                }
                DataType::Interval(IntervalUnit::DayTime) => {
                    let v = array.as_primitive::<IntervalDayTimeType>().value(i);
                    let mut b = vec![0; 12];
                    b[4..8].copy_from_slice(&v.days.to_le_bytes());
                    b[8..].copy_from_slice(&v.milliseconds.to_le_bytes());
                    b
                }
                d => panic!("not a fixed-length type: {d}"),
            })
        })
        .collect()
}

/// The bytes that compare as `v` in `order`, byte-wise.
fn sort_key(v: &[u8], order: Order) -> Vec<u8> {
    let mut k = v.to_vec();

    if order == Order::Signed {
        k[0] ^= 0x80;
    }

    k
}

/// A min and a max.
type MinMax = (Vec<u8>, Vec<u8>);

/// The null count, min and max of `values`.
fn expected(values: &[Option<Vec<u8>>], order: Order) -> (u64, Option<MinMax>) {
    let nulls = values.iter().filter(|v| v.is_none()).count() as u64;
    let key = |v: &&Vec<u8>| sort_key(v, order);
    let min = values.iter().flatten().min_by_key(key);
    let max = values.iter().flatten().max_by_key(key);
    (nulls, min.cloned().zip(max.cloned()))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Dictionary {
    Kept,
    Fallback,
    Disabled,
}

#[derive(Debug)]
struct Case {
    distinct: usize,
    null_density: f64,
    sorted: bool,
    page_rows: usize,
    dictionary: Dictionary,
    v2: bool,
    encoding: Option<NativeEncoding>,
}

impl Case {
    fn random(rng: &mut StdRng) -> Self {
        let page_rows = [1, 333, 1000, 20_000][rng.random_range(0..4)];

        Self {
            distinct: [1, 2, 7, 100, 3000][rng.random_range(0..5)],
            null_density: [0.0, 0.0, 0.1, 0.95, 1.0][rng.random_range(0..5)],
            sorted: rng.random_bool(0.25),
            page_rows,
            dictionary: [Dictionary::Kept, Dictionary::Fallback, Dictionary::Disabled]
                [rng.random_range(0..3)],
            v2: rng.random_bool(0.5),
            encoding: rng
                .random_bool(0.5)
                .then_some(NativeEncoding::DELTA_BYTE_ARRAY),
        }
    }

    fn options(&self, width: usize) -> WriteOptions {
        let mut opts = WriteOptions::new()
            .with_data_page_rows(self.page_rows)
            .with_page_header_statistics(true)
            .with_data_page_version(match self.v2 {
                false => DataPageVersion::V1,
                true => DataPageVersion::V2,
            });

        if let Some(encoding) = self.encoding {
            opts = opts.with_encoding(encoding);
        }

        match self.dictionary {
            Dictionary::Kept => opts,
            Dictionary::Fallback => opts.with_dictionary_page_bytes(40 * width),
            Dictionary::Disabled => opts.with_dictionary(false),
        }
    }

    /// The batches of the case, of `rows` rows in all.
    fn batches(&self, data_type: &DataType, rng: &mut StdRng) -> (SchemaRef, Vec<RecordBatch>) {
        let (width, order) = width_and_order(data_type);
        let rows = if self.page_rows == 1 { 300 } else { 12_000 };
        let pool = pool(data_type, self.distinct, rng);
        let keys = stored(pool.as_ref(), width);
        let mut indices: Vec<Option<u32>> = (0..rows)
            .map(|_| {
                (!rng.random_bool(self.null_density))
                    .then(|| rng.random_range(0..self.distinct as u32))
            })
            .collect();

        if self.sorted {
            indices.sort_by_key(|i| i.map(|i| sort_key(keys[i as usize].as_ref().unwrap(), order)));
        }

        let schema = Arc::new(Schema::new(vec![Field::new("v", data_type.clone(), true)]));
        let split = rows / 3;
        let batches = [&indices[..split], &indices[split..]]
            .iter()
            .map(|part| {
                let take = UInt32Array::from(part.to_vec());
                let array = arrow::compute::take(pool.as_ref(), &take, None).unwrap();
                RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap()
            })
            .collect();

        (schema, batches)
    }
}

/// The differences of `file`, written from `input`, from the model.
fn check(file: &Bytes, data_type: &DataType, input: &[Option<Vec<u8>>]) -> Vec<String> {
    let (width, order) = width_and_order(data_type);
    let mut errs = vec![];
    let (batch, metadata) = helpers::read(file);

    if stored(batch.column(0).as_ref(), width) != input {
        errs.push("values differ".to_string());
    }

    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let mut first_row = 0;

    for rg in 0..metadata.num_row_groups() {
        let rows = metadata.row_group(rg).num_rows() as usize;
        let values = &input[first_row..first_row + rows];
        first_row += rows;
        let mut pages = reader
            .get_row_group(rg)
            .unwrap()
            .get_column_page_reader(0)
            .unwrap();
        let (mut dictionary, mut dictionary_rows) = (None, 0);
        let mut data_pages = vec![];

        while let Some(page) = pages.get_next_page().unwrap() {
            let (encoding, rows, statistics) = match page {
                Page::DictionaryPage { buf, .. } => {
                    dictionary = Some(buf);
                    continue;
                }
                Page::DataPage {
                    encoding,
                    num_values,
                    statistics,
                    ..
                }
                | Page::DataPageV2 {
                    encoding,
                    num_values,
                    statistics,
                    ..
                } => (encoding, num_values as usize, statistics),
            };

            if encoding == Encoding::RLE_DICTIONARY {
                if dictionary_rows != data_pages.iter().map(|(r, _)| r).sum::<usize>() {
                    errs.push(format!("rg {rg}: dictionary-encoded page after a fallback"));
                }

                dictionary_rows += rows;
            }

            data_pages.push((rows, statistics));
        }

        // The distinct stored values of the dictionary-encoded pages
        let mut distinct: Vec<&Vec<u8>> = vec![];
        for v in values[..dictionary_rows].iter().flatten() {
            if !distinct.contains(&v) {
                distinct.push(v);
            }
        }

        match dictionary {
            Some(page) if page.iter().ne(distinct.iter().copied().flatten()) => {
                errs.push(format!(
                    "rg {rg}: dictionary page of {} values, expected {}",
                    page.len() / width,
                    distinct.len()
                ));
            }
            None if dictionary_rows > 0 => errs.push(format!("rg {rg}: no dictionary page")),
            _ => {}
        }

        if order == Order::Other {
            continue;
        }

        let index = metadata.page_index_for_row_group(rg);
        let locations = &index.offset_index(0).unwrap().page_locations;
        let Some(whole_index) = index.column_index(0) else {
            errs.push(format!("rg {rg}: no column index"));
            continue;
        };
        let ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(column_index) = whole_index else {
            errs.push(format!("rg {rg}: column index of another type"));
            continue;
        };

        if locations.len() != data_pages.len() {
            errs.push(format!("rg {rg}: {} pages indexed", locations.len()));
            continue;
        }

        let mut start = 0;
        let mut ascending = true;
        let mut descending = true;
        let mut last: Option<MinMax> = None;

        for (i, (rows, statistics)) in data_pages.iter().enumerate() {
            let ctx = format!("rg {rg} page {i}");

            if locations[i].first_row_index as usize != start {
                errs.push(format!("{ctx}: first row {}", locations[i].first_row_index));
            }

            let (nulls, min_max) = expected(&values[start..start + rows], order);
            start += rows;

            let stored_min_max = column_index.min_value(i).zip(column_index.max_value(i));
            let stored_min_max = stored_min_max.map(|(a, b)| (a.to_vec(), b.to_vec()));

            if stored_min_max != min_max || column_index.null_count(i) != Some(nulls as i64) {
                errs.push(format!(
                    "{ctx}: column index {stored_min_max:?} {:?}, expected {min_max:?} {nulls}",
                    column_index.null_count(i)
                ));
            }

            match statistics {
                Some(Statistics::FixedLenByteArray(s)) => {
                    let header = s.min_opt().zip(s.max_opt());
                    let header = header.map(|(a, b)| (a.data().to_vec(), b.data().to_vec()));

                    if header != min_max || s.null_count_opt() != Some(nulls) {
                        errs.push(format!("{ctx}: header statistics {header:?}"));
                    }
                }
                None => {}
                s => errs.push(format!("{ctx}: header statistics {s:?}")),
            }

            if let Some((min, max)) = min_max {
                if let Some((last_min, last_max)) = &last {
                    let greater = |a: &[u8], b: &[u8]| sort_key(a, order) > sort_key(b, order);
                    ascending &= !greater(last_min, &min) && !greater(last_max, &max);
                    descending &= !greater(&min, last_min) && !greater(&max, last_max);
                }

                last = Some((min, max));
            }
        }

        let boundary = match (ascending, descending) {
            (true, _) => BoundaryOrder::ASCENDING,
            (false, true) => BoundaryOrder::DESCENDING,
            (false, false) => BoundaryOrder::UNORDERED,
        };

        if whole_index.get_boundary_order() != Some(boundary) {
            errs.push(format!(
                "rg {rg}: boundary order {:?}, expected {boundary:?}",
                whole_index.get_boundary_order()
            ));
        }

        let (nulls, min_max) = expected(values, order);
        let chunk = metadata.row_group(rg).column(0).statistics();
        let chunk_min_max = chunk.and_then(|s| s.min_bytes_opt().zip(s.max_bytes_opt()));
        let chunk_min_max = chunk_min_max.map(|(a, b)| (a.to_vec(), b.to_vec()));

        if chunk_min_max != min_max || chunk.and_then(Statistics::null_count_opt) != Some(nulls) {
            errs.push(format!(
                "rg {rg}: chunk statistics {chunk:?}, expected {min_max:?}"
            ));
        }
    }

    errs
}

#[test]
fn flba_dictionaries_match_the_model() {
    let mut rng = rng(61);
    let mut failures = vec![];
    let cases = if helpers::full() { 40 } else { 8 };

    for data_type in types() {
        let (width, _) = width_and_order(&data_type);

        for _ in 0..cases {
            let case = Case::random(&mut rng);
            let (schema, batches) = case.batches(&data_type, &mut rng);
            let input: Vec<Option<Vec<u8>>> = batches
                .iter()
                .flat_map(|b| stored(b.column(0).as_ref(), width))
                .collect();
            let file = helpers::write_new(&schema, &batches, Some(case.options(width)));
            let errs = check(&file, &data_type, &input);
            failures.extend(
                errs.into_iter()
                    .map(|e| format!("{data_type} {case:?}: {e}")),
            );
        }
    }

    for f in failures.iter().take(30) {
        eprintln!("{f}");
    }

    assert!(failures.is_empty(), "{} failures", failures.len());
}
