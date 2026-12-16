//! Reference checks of bloom filters and distinct counts: differential
//! against `parquet::arrow::ArrowWriter` fed the *materialized* (plain)
//! input, and probed the way a reader probes (`ArrowSbbf` with the Arrow
//! values, and `Sbbf::check` with the read-back typed values).

#![allow(dead_code)]

use crate::helpers as common;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use parquet::arrow::bloom_filter::ArrowSbbf;
use parquet::basic::Encoding;
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::{ReaderProperties, WriterProperties};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::serialized_reader::ReadOptionsBuilder;
use parquet::file::statistics::Statistics;
use rand::RngExt;
use rand::rngs::StdRng;

pub fn bitset(filter: &Sbbf) -> Vec<u8> {
    let mut out = Vec::new();
    filter.write_bitset(&mut out).unwrap();
    out
}

pub use super::invariants::reference::try_write_new as write_new;

pub fn write_old(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: WriterProperties,
) -> Result<Bytes, String> {
    let mut out = Vec::new();
    let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props))
        .map_err(|e| e.to_string())?;

    for b in batches {
        w.write(b).map_err(|e| e.to_string())?;
    }

    w.close().map_err(|e| e.to_string())?;
    Ok(Bytes::from(out))
}

/// Filters per row group per leaf column, read the way readers read them.
pub fn filters(file: &Bytes) -> (Arc<ParquetMetaData>, Vec<Vec<Option<Sbbf>>>) {
    let options = ReadOptionsBuilder::new()
        .with_reader_properties(
            ReaderProperties::builder()
                .set_read_bloom_filter(true)
                .build(),
        )
        .build();

    let reader = SerializedFileReader::new_with_options(file.clone(), options).unwrap();
    let md = Arc::new(reader.metadata().clone());
    let mut out: Vec<Vec<Option<Sbbf>>> = vec![];
    for rg in 0..reader.num_row_groups() {
        let r = reader.get_row_group(rg).unwrap();
        let n = md.row_group(rg).num_columns();
        out.push(
            (0..n)
                .map(|c| r.get_column_bloom_filter(c).cloned())
                .collect(),
        );

        // Also through the column chunk API
        for (c, filter) in out[rg].iter().enumerate() {
            let a = Sbbf::read_from_column_chunk(md.row_group(rg).column(c), file).unwrap();
            assert_eq!(
                a.as_ref().map(bitset),
                filter.as_ref().map(bitset),
                "read paths disagree"
            );
        }
    }

    (md, out)
}

fn distinct(md: &ParquetMetaData, rg: usize, c: usize) -> Option<u64> {
    md.row_group(rg)
        .column(c)
        .statistics()
        .and_then(Statistics::distinct_count_opt)
}

fn has_non_dict_page(md: &ParquetMetaData, rg: usize, c: usize) -> Option<bool> {
    let col = md.row_group(rg).column(c);

    col.page_encoding_stats().map(|s| {
        s.iter().any(|p| {
            matches!(
                p.page_type,
                parquet::basic::PageType::DATA_PAGE | parquet::basic::PageType::DATA_PAGE_V2
            ) && !matches!(
                p.encoding,
                Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
            )
        })
    })
}

/// Compares the filters and distinct counts of `new` with `old`'s, the
/// reference file for the same rows.
pub fn compare(
    ctx: &str,
    old: &Bytes,
    new: &Bytes,
    props: &WriterProperties,
    errs: &mut Vec<String>,
    stats: &mut Stats,
) {
    let (omd, of) = filters(old);
    let (_, nf) = filters(new);
    let nmd = Arc::new(common::read_full_metadata(new));

    if omd.num_row_groups() != nmd.num_row_groups() {
        errs.push(format!(
            "{ctx}: {} vs {} row groups",
            omd.num_row_groups(),
            nmd.num_row_groups()
        ));
        return;
    }

    for rg in 0..omd.num_row_groups() {
        if omd.row_group(rg).num_rows() != nmd.row_group(rg).num_rows() {
            errs.push(format!("{ctx}: rg {rg} rows differ"));
            return;
        }

        for c in 0..omd.row_group(rg).num_columns() {
            let path = nmd.row_group(rg).column(c).column_path().clone();
            let bloom_on = props.bloom_filter_properties(&path).is_some();
            let need = bloom_on
                && (props.bloom_filter_for_dictionary_encoded_chunks()
                    || has_non_dict_page(&nmd, rg, c).unwrap_or(true));

            match (&of[rg][c], &nf[rg][c]) {
                (Some(o), Some(n)) => {
                    stats.compared += 1;

                    if bitset(o) != bitset(n) {
                        errs.push(format!(
                            "{ctx}: rg {rg} col {c}: bitset differs ({} vs {} blocks)",
                            o.num_blocks(),
                            n.num_blocks()
                        ));
                    }
                }
                (None, None) => {}
                (o, n) => {
                    stats.presence_diff += 1;

                    if n.is_some() != need {
                        errs.push(format!(
                            "{ctx}: rg {rg} col {c}: filter present {} (reference {}), expected {need}",
                            n.is_some(),
                            o.is_some()
                        ));
                    }
                }
            }

            if n_filter_needed_missing(need, nf[rg][c].as_ref()) {
                errs.push(format!("{ctx}: rg {rg} col {c}: filter missing"));
            }

            let (od, density) = (distinct(&omd, rg, c), distinct(&nmd, rg, c));

            if props.write_row_group_number_distinct_values() {
                stats.distinct_compared += 1;
            }

            if od != density {
                errs.push(format!(
                    "{ctx}: rg {rg} col {c}: distinct count {density:?}, reference {od:?}"
                ));
            }
        }
    }
}

fn n_filter_needed_missing(need: bool, f: Option<&Sbbf>) -> bool {
    need && f.is_none()
}

#[derive(Default, Debug)]
pub struct Stats {
    pub cases: usize,
    pub compared: usize,
    pub presence_diff: usize,
    pub distinct_compared: usize,
    pub probed: usize,
}

/// Probes every valid value of `columns` (flat, one per leaf, the Arrow
/// input of the rows of the file in order) in the filter of its row group
/// with `ArrowSbbf`, as an Arrow reader would.
pub fn probe_flat(
    ctx: &str,
    file: &Bytes,
    columns: &[ArrayRef],
    fields: &[FieldRef],
    errs: &mut Vec<String>,
    stats: &mut Stats,
) {
    let (md, f) = filters(file);
    let mut start = 0;
    for rg in 0..md.num_row_groups() {
        let rows = md.row_group(rg).num_rows() as usize;

        for (c, (col, field)) in columns.iter().zip(fields).enumerate() {
            let Some(filter) = &f[rg][c] else { continue };
            let descr = md.row_group(rg).column(c).column_descr();
            let sbbf = match ArrowSbbf::try_new(filter, descr, field.data_type().clone()) {
                Ok(s) => s,
                Err(e) => {
                    errs.push(format!("{ctx}: ArrowSbbf::try_new: {e}"));
                    continue;
                }
            };

            let slice = col.slice(start, rows);
            let found = match sbbf.check(slice.as_ref()) {
                Ok(f) => f,
                Err(e) => {
                    errs.push(format!("{ctx}: ArrowSbbf::check: {e}"));
                    continue;
                }
            };

            let logical = slice.logical_nulls();

            for i in 0..rows {
                if logical.as_ref().is_some_and(|n| n.is_null(i)) {
                    continue;
                }

                stats.probed += 1;

                if !(found.is_valid(i) && found.value(i)) {
                    errs.push(format!(
                        "{ctx}: rg {rg} col {c} row {}: value missing from the bloom filter",
                        start + i
                    ));
                    break;
                }
            }
        }

        start += rows;
    }
}

/// Probes every value read back from `file` (with `parquet`'s column
/// readers, as typed physical values) in its chunk's filter with
/// `Sbbf::check` of the reader-side value type.
pub fn probe_physical(ctx: &str, file: &Bytes, errs: &mut Vec<String>, stats: &mut Stats) {
    use parquet::column::reader::ColumnReader;
    use parquet::data_type::*;
    let (md, f) = filters(file);
    let reader = SerializedFileReader::new(file.clone()).unwrap();

    for rg in 0..md.num_row_groups() {
        let r = reader.get_row_group(rg).unwrap();

        for c in 0..md.row_group(rg).num_columns() {
            let Some(filter) = &f[rg][c] else { continue };
            let n = md.row_group(rg).column(c).num_values() as usize;
            let mut miss = None;
            macro_rules! go {
                ($rd:expr, $t:ty, $check:expr) => {{
                    let mut rd = $rd;
                    let mut vals: Vec<$t> = Vec::with_capacity(n);
                    let mut def = Vec::with_capacity(n);
                    let mut rep = Vec::with_capacity(n);
                    loop {
                        let (recs, _, _) = rd
                            .read_records(n.max(1), Some(&mut def), Some(&mut rep), &mut vals)
                            .unwrap();

                        if recs == 0 {
                            break;
                        }
                    }

                    for v in &vals {
                        stats.probed += 1;
                        if !$check(filter, v) {
                            miss = Some(format!("{v:?}"));
                            break;
                        }
                    }
                }};
            }

            match r.get_column_reader(c).unwrap() {
                ColumnReader::BoolColumnReader(rd) => {
                    go!(rd, bool, |f: &Sbbf, v: &bool| f.check(v))
                }
                ColumnReader::Int32ColumnReader(rd) => {
                    go!(rd, i32, |f: &Sbbf, v: &i32| f.check(v))
                }
                ColumnReader::Int64ColumnReader(rd) => {
                    go!(rd, i64, |f: &Sbbf, v: &i64| f.check(v))
                }
                ColumnReader::Int96ColumnReader(rd) => {
                    go!(rd, Int96, |f: &Sbbf, v: &Int96| f.check(v))
                }
                ColumnReader::FloatColumnReader(rd) => {
                    go!(rd, f32, |f: &Sbbf, v: &f32| f.check(v))
                }
                ColumnReader::DoubleColumnReader(rd) => {
                    go!(rd, f64, |f: &Sbbf, v: &f64| f.check(v))
                }
                ColumnReader::ByteArrayColumnReader(rd) => {
                    go!(rd, ByteArray, |f: &Sbbf, v: &ByteArray| f.check(v)
                        && f.check(v.data()))
                }
                ColumnReader::FixedLenByteArrayColumnReader(rd) => {
                    go!(rd, FixedLenByteArray, |f: &Sbbf, v: &FixedLenByteArray| f
                        .check(v)
                        && f.check(v.data()))
                }
            }

            if let Some(v) = miss {
                errs.push(format!(
                    "{ctx}: rg {rg} col {c}: read-back value {v} missing from the bloom filter"
                ));
            }
        }
    }
}

/// `a` with dictionary and run-end layers expanded into plain values.
pub fn flatten(a: &dyn Array) -> ArrayRef {
    if let Some(d) = a.as_any_dictionary_opt() {
        let values = flatten(d.values().as_ref());
        let keys = arrow::compute::cast(d.keys(), &DataType::UInt64).unwrap();
        return arrow::compute::take(values.as_ref(), keys.as_primitive::<UInt64Type>(), None)
            .unwrap();
    }

    if let DataType::RunEndEncoded(..) = a.data_type() {
        let data = a.to_data();
        let ends = make_array(data.child_data()[0].clone());
        let ends = arrow::compute::cast(&ends, &DataType::Int64).unwrap();
        let ends = ends.as_primitive::<Int64Type>();
        let values = flatten(make_array(data.child_data()[1].clone()).as_ref());
        let (off, len) = (data.offset(), data.len());
        let mut idx = Vec::with_capacity(len);
        let mut p = 0;
        for i in off..off + len {
            while ends.value(p) as usize <= i {
                p += 1;
            }
            idx.push(p as u64);
        }

        let idx = UInt64Array::from(idx);

        return arrow::compute::take(values.as_ref(), &idx, None).unwrap();
    }

    if matches!(a.data_type(), DataType::Null) {
        return Arc::new(Int32Array::new_null(a.len()));
    }

    make_array(a.to_data())
}

/// The input forms of a leaf.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Form {
    Plain,
    Dict8,
    Dict32,
    DictU32,
    Ree,
    DictDict,
    ReeDict,
    DictRee,
    ReeRee,
    DictDictDict,
    SlicedDictDict,
    SlicedReeDict,
    SlicedDictRee,
}

pub const FORMS: [Form; 11] = [
    Form::Plain,
    Form::Dict8,
    Form::Dict32,
    Form::DictU32,
    Form::Ree,
    Form::DictDict,
    Form::ReeDict,
    Form::DictRee,
    Form::ReeRee,
    Form::DictDictDict,
    Form::SlicedDictDict,
];

fn dict<K: ArrowDictionaryKeyType>(keys: Vec<Option<usize>>, values: ArrayRef) -> ArrayRef
where
    K::Native: TryFrom<usize>,
    <K::Native as TryFrom<usize>>::Error: std::fmt::Debug,
{
    let keys: PrimitiveArray<K> = keys
        .into_iter()
        .map(|k| k.map(|k| K::Native::try_from(k).unwrap()))
        .collect();
    Arc::new(DictionaryArray::<K>::try_new(keys, values).unwrap())
}

/// A run array of `len` rows whose runs take values of `values` in order,
/// cycling, with run lengths 1..=4.
fn ree(values: ArrayRef, len: usize, rng: &mut StdRng) -> ArrayRef {
    let mut ends = vec![];
    let mut at = 0i32;
    while (at as usize) < len {
        at = (at + rng.random_range(1..=4)).min(len as i32);
        ends.push(at);
    }

    let n = ends.len();

    // n runs, each needs a value: pick values with repetition
    let idx: UInt32Array = (0..n)
        .map(|_| Some(rng.random_range(0..values.len()) as u32))
        .collect();

    let vals = arrow::compute::take(values.as_ref(), &idx, None).unwrap();
    let ends = Int32Array::from(ends);
    Arc::new(RunArray::<Int32Type>::try_new(&ends, vals.as_ref()).unwrap())
}

/// `len` rows over `pool` (whose values may be null) in `form`, with roughly
/// `nulls` null keys at the outer layer.
pub fn input(form: Form, pool: &ArrayRef, len: usize, nulls: f64, rng: &mut StdRng) -> ArrayRef {
    let n = pool.len();
    let keys = |len: usize, n: usize, rng: &mut StdRng| -> Vec<Option<usize>> {
        (0..len)
            .map(|_| (!rng.random_bool(nulls)).then(|| rng.random_range(0..n)))
            .collect()
    };

    match form {
        Form::Plain => {
            let k = keys(len, n, rng);
            let idx: UInt64Array = k.iter().map(|k| k.map(|k| k as u64)).collect();
            arrow::compute::take(pool.as_ref(), &idx, None).unwrap()
        }
        Form::Dict8 => dict::<Int16Type>(keys(len, n, rng), Arc::clone(pool)),
        Form::Dict32 => dict::<Int32Type>(keys(len, n, rng), Arc::clone(pool)),
        Form::DictU32 => dict::<UInt32Type>(keys(len, n, rng), Arc::clone(pool)),
        Form::Ree => ree(Arc::clone(pool), len, rng),
        Form::DictDict => {
            let m = (n * 2).max(1);
            let inner = dict::<Int32Type>(keys(m, n, rng), Arc::clone(pool));
            dict::<Int32Type>(keys(len, m, rng), inner)
        }
        Form::ReeDict => {
            let m = (n * 2).max(1);
            let inner = dict::<Int32Type>(keys(m, n, rng), Arc::clone(pool));
            ree(inner, len, rng)
        }
        Form::DictRee => {
            let m = (n * 2).max(1);
            let inner = ree(Arc::clone(pool), m, rng);
            dict::<Int32Type>(keys(len, m, rng), inner)
        }
        Form::ReeRee => {
            let m = (n * 2).max(1);
            let inner = ree(Arc::clone(pool), m, rng);
            ree(inner, len, rng)
        }
        Form::DictDictDict => {
            let m = (n * 2).max(1);
            let inner = dict::<Int32Type>(keys(m, n, rng), Arc::clone(pool));
            let mid = dict::<UInt16Type>(
                (0..m * 2).map(|_| Some(rng.random_range(0..m))).collect(),
                inner,
            );

            dict::<Int32Type>(keys(len, m * 2, rng), mid)
        }
        Form::SlicedReeDict => {
            let m = (n * 2).max(1);
            let inner = dict::<Int32Type>(keys(m + 9, n, rng), Arc::clone(pool)).slice(4, m);
            ree(inner, len + 13, rng).slice(6, len)
        }
        Form::SlicedDictRee => {
            let m = (n * 2).max(1);
            let inner = ree(Arc::clone(pool), m + 11, rng).slice(5, m);
            dict::<Int32Type>(keys(len + 3, m, rng), inner).slice(2, len)
        }
        Form::SlicedDictDict => {
            let m = (n * 2).max(1);
            let inner = dict::<Int32Type>(keys(m + 10, n, rng), Arc::clone(pool)).slice(3, m);
            let outer = dict::<Int32Type>(keys(len + 20, m, rng), inner);
            outer.slice(7, len)
        }
    }
}

/// Every flat type the writer supports.
pub fn types() -> Vec<DataType> {
    let mut t = common::supported_types();
    t.push(DataType::Boolean);
    t.extend(common::flba::flba_types());
    t.push(DataType::Decimal128(5, 2));
    t.push(DataType::Decimal256(9, 0));
    t.push(DataType::Decimal32(3, 0));
    t
}

/// A pool of `n` values of `dt`, with specials.
pub fn pool(dt: &DataType, n: usize, null_density: f64, rng: &mut StdRng) -> ArrayRef {
    use DataType::*;

    match dt {
        Boolean => {
            let v: BooleanArray = (0..n)
                .map(|_| (!rng.random_bool(null_density)).then(|| rng.random_bool(0.5)))
                .collect();
            Arc::new(v)
        }
        FixedSizeBinary(_) | Decimal128(19.., _) | Decimal256(19.., _) | Float16 | Interval(_) => {
            let ids: Vec<Option<u64>> = (0..n)
                .map(|i| {
                    (!rng.random_bool(null_density)).then(|| {
                        if i % 97 == 5 {
                            common::flba::SPECIAL + (i as u64 % 16)
                        } else {
                            rng.random::<u64>()
                        }
                    })
                })
                .collect();

            common::flba::flba_array(dt, &ids)
        }
        _ => common::random_array(dt, n, null_density, rng),
    }
}
