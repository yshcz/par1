//! Checks every statistic, page header, dictionary page and page index entry
//! of a file against the physical values stored in it, independently of how
//! the writer computed them.

#![allow(dead_code, reason = "each test binary uses a subset")]

pub mod raw;
pub mod reference;

use std::collections::BTreeSet;

use bytes::Bytes;
use par1_arrow::writer::{ColumnPath, DataPageVersion, StatisticsLevel, WriteOptions};
use par1_tests::reference::{compression_to_parquet, encoding_to_parquet};
use parquet::basic::{
    BoundaryOrder, Compression, Encoding, PageType, SortOrder, Type as PhysicalType,
};
use parquet::bloom_filter::Sbbf;
use parquet::column::page::Page;
use parquet::column::reader::ColumnReader;
use parquet::file::metadata::{
    ColumnChunkMetaData, PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader,
};
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::statistics::Statistics;
use parquet::schema::types::ColumnDescriptor;

fn native_path(path: &parquet::schema::types::ColumnPath) -> ColumnPath {
    ColumnPath::new(path.parts().to_vec())
}

pub use super::flba::{FlbaOrder, flba_order};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    Num(i128),
    Bytes(Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Val {
    pub key: Key,
    pub nan: bool,
}

fn f32_key(v: f32) -> i128 {
    let bits = v.to_bits() as i32;
    (bits ^ ((((bits >> 31) as u32) >> 1) as i32)) as i128
}

fn f64_key(v: f64) -> i128 {
    let bits = v.to_bits() as i64;
    (bits ^ ((((bits >> 63) as u64) >> 1) as i64)) as i128
}

fn f16_key(bits: u16) -> i128 {
    let bits = bits as i16;
    (bits ^ ((((bits >> 15) as u16) >> 1) as i16)) as i128
}

fn f16_is_nan(bits: u16) -> bool {
    bits & 0x7C00 == 0x7C00 && bits & 0x03FF != 0
}

/// Whether `descr` is a Parquet `GEOMETRY` or `GEOGRAPHY` column.
pub fn is_geospatial(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::BYTE_ARRAY
        && matches!(
            descr.logical_type_ref(),
            Some(
                parquet::basic::LogicalType::Geometry(_)
                    | parquet::basic::LogicalType::Geography(_)
            )
        )
}

/// Whether the column's values have no order, so that it can have no
/// min and max.
pub fn unordered(descr: &ColumnDescriptor) -> bool {
    (descr.physical_type() == PhysicalType::FIXED_LEN_BYTE_ARRAY
        && flba_order(descr) == FlbaOrder::Undefined)
        || (descr.physical_type() == PhysicalType::BYTE_ARRAY
            && descr.sort_order() == SortOrder::UNDEFINED)
}

fn is_float(descr: &ColumnDescriptor) -> bool {
    match descr.physical_type() {
        PhysicalType::FLOAT | PhysicalType::DOUBLE => true,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => flba_order(descr) == FlbaOrder::Float16,
        _ => false,
    }
}

/// The key of a `FIXED_LEN_BYTE_ARRAY` value, which statistics may have
/// truncated, in the order of the column.
fn flba_val(order: FlbaOrder, bytes: &[u8]) -> Result<Val, String> {
    Ok(match order {
        FlbaOrder::Unsigned | FlbaOrder::Undefined => Val {
            key: Key::Bytes(bytes.to_vec()),
            nan: false,
        },
        FlbaOrder::Signed => {
            let mut b = bytes.to_vec();

            if let Some(first) = b.first_mut() {
                *first ^= 0x80;
            }

            Val {
                key: Key::Bytes(b),
                nan: false,
            }
        }
        FlbaOrder::Float16 => {
            let bits = u16::from_le_bytes(
                bytes
                    .try_into()
                    .map_err(|_| format!("bad 2-byte stat {bytes:?}"))?,
            );

            Val {
                key: Key::Num(f16_key(bits)),
                nan: f16_is_nan(bits),
            }
        }
    })
}

/// Parses a PLAIN-encoded statistics value of the column.
pub fn parse(descr: &ColumnDescriptor, bytes: &[u8]) -> Result<Val, String> {
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED;
    let le4 = |b: &[u8]| -> Result<[u8; 4], String> {
        b.try_into().map_err(|_| format!("bad 4-byte stat {b:?}"))
    };

    let le8 = |b: &[u8]| -> Result<[u8; 8], String> {
        b.try_into().map_err(|_| format!("bad 8-byte stat {b:?}"))
    };

    Ok(match descr.physical_type() {
        PhysicalType::INT32 => {
            let v = i32::from_le_bytes(le4(bytes)?);
            Val {
                key: Key::Num(if unsigned {
                    v as u32 as i128
                } else {
                    v as i128
                }),
                nan: false,
            }
        }
        PhysicalType::INT64 => {
            let v = i64::from_le_bytes(le8(bytes)?);
            Val {
                key: Key::Num(if unsigned {
                    v as u64 as i128
                } else {
                    v as i128
                }),
                nan: false,
            }
        }
        PhysicalType::FLOAT => {
            let v = f32::from_le_bytes(le4(bytes)?);
            Val {
                key: Key::Num(f32_key(v)),
                nan: v.is_nan(),
            }
        }
        PhysicalType::DOUBLE => {
            let v = f64::from_le_bytes(le8(bytes)?);
            Val {
                key: Key::Num(f64_key(v)),
                nan: v.is_nan(),
            }
        }
        PhysicalType::BYTE_ARRAY => Val {
            key: Key::Bytes(bytes.to_vec()),
            nan: false,
        },
        PhysicalType::BOOLEAN => match bytes {
            [b @ (0 | 1)] => Val {
                key: Key::Num(i128::from(*b)),
                nan: false,
            },
            _ => return Err(format!("bad boolean stat {bytes:?}")),
        },
        PhysicalType::FIXED_LEN_BYTE_ARRAY => flba_val(flba_order(descr), bytes)?,
        t @ PhysicalType::INT96 => return Err(format!("unexpected physical type {t}")),
    })
}

/// The levels of one column chunk: for each, its definition and repetition
/// level and its physical value (None = below the maximum definition level).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ChunkLevels {
    pub vals: Vec<Option<Val>>,
    pub defs: Vec<i16>,
    /// Empty without repetition levels.
    pub reps: Vec<i16>,
}

impl ChunkLevels {
    /// Whether level `i` starts a row.
    pub fn row_start(&self, i: usize) -> bool {
        self.reps.is_empty() || self.reps[i] == 0
    }

    /// The rows starting in levels `r`.
    pub fn rows_in(&self, r: std::ops::Range<usize>) -> usize {
        if self.reps.is_empty() {
            r.len()
        } else {
            self.reps[r].iter().filter(|&&x| x == 0).count()
        }
    }
}

impl PartialEq for Val {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.nan == other.nan
    }
}

/// The physical values (None = null) of one column chunk, one per level.
pub fn chunk_values(
    reader: &SerializedFileReader<Bytes>,
    rg: usize,
    col: usize,
    rows: usize,
) -> Vec<Option<Val>> {
    chunk_levels(reader, rg, col, rows).vals
}

/// The levels of the column chunk `col` of row group `rg`, of `rows` rows.
pub fn chunk_levels(
    reader: &SerializedFileReader<Bytes>,
    rg: usize,
    col: usize,
    rows: usize,
) -> ChunkLevels {
    let rgr = reader.get_row_group(rg).unwrap();
    let descr = rgr.metadata().column(col).column_descr_ptr();
    let unsigned = descr.sort_order() == SortOrder::UNSIGNED;
    let max_def = descr.max_def_level();
    let max_rep = descr.max_rep_level();
    let cr = rgr.get_column_reader(col).unwrap();
    let mut defs: Vec<i16> = Vec::new();
    let mut reps: Vec<i16> = Vec::new();
    let mut out = Vec::with_capacity(rows);
    macro_rules! read {
        ($r:expr, $conv:expr) => {{
            let mut r = $r;
            let mut values = Vec::new();
            loop {
                let (recs, _, _) = r
                    .read_records(
                        rows.max(1),
                        if max_def > 0 { Some(&mut defs) } else { None },
                        if max_rep > 0 { Some(&mut reps) } else { None },
                        &mut values,
                    )
                    .unwrap();

                if recs == 0 {
                    break;
                }
            }

            let conv = $conv;

            if max_def == 0 {
                for v in values {
                    out.push(Some(conv(v)));
                }
            } else {
                let mut it = values.into_iter();
                for d in &defs {
                    if *d == max_def {
                        out.push(Some(conv(it.next().expect("value for level"))));
                    } else {
                        out.push(None);
                    }
                }

                assert!(it.next().is_none(), "more values than levels");
            }
        }};
    }

    match cr {
        ColumnReader::Int32ColumnReader(r) => read!(r, |v: i32| Val {
            key: Key::Num(if unsigned {
                v as u32 as i128
            } else {
                v as i128
            }),
            nan: false
        }),
        ColumnReader::Int64ColumnReader(r) => read!(r, |v: i64| Val {
            key: Key::Num(if unsigned {
                v as u64 as i128
            } else {
                v as i128
            }),
            nan: false
        }),
        ColumnReader::FloatColumnReader(r) => read!(r, |v: f32| Val {
            key: Key::Num(f32_key(v)),
            nan: v.is_nan()
        }),
        ColumnReader::DoubleColumnReader(r) => read!(r, |v: f64| Val {
            key: Key::Num(f64_key(v)),
            nan: v.is_nan()
        }),
        ColumnReader::ByteArrayColumnReader(r) => {
            read!(r, |v: parquet::data_type::ByteArray| Val {
                key: Key::Bytes(v.data().to_vec()),
                nan: false
            })
        }
        ColumnReader::BoolColumnReader(r) => read!(r, |v: bool| Val {
            key: Key::Num(i128::from(v)),
            nan: false
        }),
        ColumnReader::FixedLenByteArrayColumnReader(r) => {
            let order = flba_order(&descr);
            let width = descr.type_length() as usize;
            read!(r, |v: parquet::data_type::FixedLenByteArray| {
                assert_eq!(v.data().len(), width, "FLBA value of the wrong width");
                flba_val(order, v.data()).unwrap()
            })
        }
        ColumnReader::Int96ColumnReader(_) => panic!("unexpected INT96 column"),
    }

    if max_def == 0 {
        defs = vec![0; out.len()];
    }

    ChunkLevels {
        vals: out,
        defs,
        reps,
    }
}

/// The PLAIN encoding of the valid values of the column chunk `col` of row
/// group `rg`, of `rows` rows, which its bloom filter holds the hashes of:
/// little-endian numbers, one byte per boolean, the bytes of byte arrays.
pub fn chunk_plain_values(
    reader: &SerializedFileReader<Bytes>,
    rg: usize,
    col: usize,
    rows: usize,
) -> Vec<Vec<u8>> {
    let rgr = reader.get_row_group(rg).unwrap();
    let descr = rgr.metadata().column(col).column_descr_ptr();
    let (max_def, max_rep) = (descr.max_def_level(), descr.max_rep_level());
    let mut defs: Vec<i16> = Vec::new();
    let mut reps: Vec<i16> = Vec::new();
    let mut out = Vec::new();
    macro_rules! read {
        ($r:expr, $conv:expr) => {{
            let mut r = $r;
            let mut values = Vec::new();
            loop {
                let (recs, _, _) = r
                    .read_records(
                        rows.max(1),
                        (max_def > 0).then_some(&mut defs),
                        (max_rep > 0).then_some(&mut reps),
                        &mut values,
                    )
                    .unwrap();

                if recs == 0 {
                    break;
                }
            }

            out.extend(values.into_iter().map($conv));
        }};
    }

    match rgr.get_column_reader(col).unwrap() {
        ColumnReader::BoolColumnReader(r) => read!(r, |v: bool| vec![u8::from(v)]),
        ColumnReader::Int32ColumnReader(r) => read!(r, |v: i32| v.to_le_bytes().to_vec()),
        ColumnReader::Int64ColumnReader(r) => read!(r, |v: i64| v.to_le_bytes().to_vec()),
        ColumnReader::FloatColumnReader(r) => read!(r, |v: f32| v.to_le_bytes().to_vec()),
        ColumnReader::DoubleColumnReader(r) => read!(r, |v: f64| v.to_le_bytes().to_vec()),
        ColumnReader::ByteArrayColumnReader(r) => {
            read!(r, |v: parquet::data_type::ByteArray| v.data().to_vec())
        }
        ColumnReader::FixedLenByteArrayColumnReader(r) => {
            read!(r, |v: parquet::data_type::FixedLenByteArray| v
                .data()
                .to_vec())
        }
        ColumnReader::Int96ColumnReader(_) => panic!("unexpected INT96 column"),
    }

    out
}

/// The bitset of `filter`.
pub fn bitset(filter: &Sbbf) -> Vec<u8> {
    let mut out = Vec::new();
    filter.write_bitset(&mut out).unwrap();
    out
}

/// The bloom filter expected for the chunk of the column at `path` with the
/// values `values` (see [`chunk_plain_values`]), if `props` give the column one.
pub fn expected_bloom_filter(
    props: &WriteOptions,
    path: &parquet::schema::types::ColumnPath,
    values: &[Vec<u8>],
) -> Option<Sbbf> {
    let p = props.column_bloom_filter(&native_path(path))?;
    let ndv = p.ndv().expect("column_bloom_filter resolves ndv");
    let mut filter = Sbbf::new_with_ndv_fpp(ndv, p.fpp()).unwrap();
    for v in values {
        filter.insert(v.as_slice());
    }

    filter.fold_to_target_fpp(p.fpp());
    Some(filter)
}

/// Checks the bloom filter of the column chunk `col` of `file`: where its
/// metadata says it is, readable, holding every value of the chunk, and with
/// `props`, present exactly where `par1` writes one and equal to the filter
/// expected for these values.
fn check_bloom_filter(
    ctx: &str,
    file: &Bytes,
    col: &ColumnChunkMetaData,
    data_pages: &[&PageInfo],
    values: &[Vec<u8>],
    props: Option<&WriteOptions>,
    errs: &mut Vec<String>,
) {
    let filter = match Sbbf::read_from_column_chunk(col, file) {
        Ok(f) => f,
        Err(e) => {
            errs.push(format!("{ctx}: bloom filter unreadable: {e}"));
            return;
        }
    };

    match (col.bloom_filter_offset(), col.bloom_filter_length()) {
        (None, None) => {}
        (Some(offset), Some(length)) => {
            let (chunk_start, chunk_len) = col.byte_range();
            let (start, end) = (offset as u64, offset as u64 + length as u64);

            if offset < 4 || length <= 0 || end > file.len() as u64 - 8 {
                errs.push(format!(
                    "{ctx}: bloom filter at {offset}+{length} outside the file"
                ));
            } else if start < chunk_start + chunk_len && chunk_start < end {
                errs.push(format!("{ctx}: bloom filter overlaps its column chunk"));
            } else if let Err(e) = Sbbf::from_bytes(&file[start as usize..end as usize]) {
                errs.push(format!("{ctx}: bloom filter length {length} wrong: {e}"));
            }
        }
        (o, l) => errs.push(format!(
            "{ctx}: bloom filter offset {o:?} with length {l:?}"
        )),
    }

    if let Some(f) = &filter
        && let Some(v) = values.iter().find(|v| !f.check(v.as_slice()))
    {
        errs.push(format!("{ctx}: value {v:?} missing from the bloom filter"));
    }

    let Some(props) = props else {
        return;
    };

    let path = col.column_descr().path();
    let dictionary_only = data_pages.iter().all(|p| {
        matches!(
            p.encoding,
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        )
    });

    let expected = (col.column_type() != PhysicalType::BOOLEAN)
        .then(|| expected_bloom_filter(props, path, values))
        .flatten()
        .filter(|_| props.bloom_filter_for_dictionary() || !dictionary_only);

    match (&filter, expected) {
        (None, None) => {}
        (Some(_), None) => errs.push(format!("{ctx}: unexpected bloom filter")),
        (None, Some(_)) => errs.push(format!("{ctx}: bloom filter missing")),
        (Some(f), Some(e)) => {
            if bitset(f) != bitset(&e) {
                errs.push(format!(
                    "{ctx}: bloom filter of {} blocks differs from parquet's of {}",
                    f.num_blocks(),
                    e.num_blocks()
                ));
            }
        }
    }
}

fn geo_stats_equal(
    actual: Option<&parquet::geospatial::statistics::GeospatialStatistics>,
    expected: Option<&par1_format::geospatial::GeospatialStatistics>,
) -> bool {
    match (actual, expected) {
        (None, None) => true,
        (Some(a), Some(e)) => {
            let types_eq = a.geospatial_types().map(Vec::as_slice) == e.geospatial_types();
            let bbox_eq = match (a.bounding_box(), e.bbox()) {
                (None, None) => true,
                (Some(ab), Some(eb)) => {
                    ab.get_xmin().to_bits() == eb.xmin().to_bits()
                        && ab.get_xmax().to_bits() == eb.xmax().to_bits()
                        && ab.get_ymin().to_bits() == eb.ymin().to_bits()
                        && ab.get_ymax().to_bits() == eb.ymax().to_bits()
                        && ab.get_zmin().map(f64::to_bits) == eb.zmin().map(f64::to_bits)
                        && ab.get_zmax().map(f64::to_bits) == eb.zmax().map(f64::to_bits)
                        && ab.get_mmin().map(f64::to_bits) == eb.mmin().map(f64::to_bits)
                        && ab.get_mmax().map(f64::to_bits) == eb.mmax().map(f64::to_bits)
                }
                _ => false,
            };
            types_eq && bbox_eq
        }
        _ => false,
    }
}

fn check_geospatial_statistics(
    ctx: &str,
    descr: &ColumnDescriptor,
    col: &ColumnChunkMetaData,
    plain: &[Vec<u8>],
    props: Option<&WriteOptions>,
    errs: &mut Vec<String>,
) {
    let actual = col.geo_statistics();
    if !is_geospatial(descr) {
        if actual.is_some() {
            errs.push(format!(
                "{ctx}: unexpected geospatial_statistics on non-geospatial column"
            ));
        }
        return;
    }

    let is_geometry = matches!(
        descr.logical_type_ref(),
        Some(parquet::basic::LogicalType::Geometry(_))
    );

    if let Some(props) = props {
        let level = props.column_statistics(&native_path(descr.path()));
        if level == StatisticsLevel::None {
            if actual.is_some() {
                errs.push(format!(
                    "{ctx}: geospatial_statistics emitted despite StatisticsLevel::None"
                ));
            }
            return;
        }
        if !props.has_custom_geo_stats() {
            let expected = if is_geometry {
                let mut bounder = par1_ir::geospatial::WkbGeometryBounder::new();
                for wkb in plain {
                    bounder.update_wkb(wkb);
                }
                bounder.finish()
            } else {
                None
            };
            if !geo_stats_equal(actual, expected.as_ref()) {
                errs.push(format!(
                    "{ctx}: geospatial_statistics {actual:?} != expected {expected:?}"
                ));
            }
        }
    } else if is_geometry && actual.is_some() {
        let mut bounder = par1_ir::geospatial::WkbGeometryBounder::new();
        for wkb in plain {
            bounder.update_wkb(wkb);
        }
        let expected = bounder.finish();
        if !geo_stats_equal(actual, expected.as_ref()) {
            errs.push(format!(
                "{ctx}: geospatial_statistics {actual:?} != expected {expected:?}"
            ));
        }
    }
}

/// Checks that the distinct count of the chunk `col`, if any, counts its
/// PLAIN values `values`, and with `props`, that the chunk has one exactly
/// where `parquet` writes one.
fn check_distinct_count(
    ctx: &str,
    col: &ColumnChunkMetaData,
    values: &[Vec<u8>],
    props: Option<&WriteOptions>,
    errs: &mut Vec<String>,
) {
    let distinct = values.iter().collect::<BTreeSet<_>>().len() as u64;
    let count = col.statistics().and_then(Statistics::distinct_count_opt);
    let expected = match props {
        Some(p) if !p.row_group_distinct_counts() => None,
        Some(_) if col.statistics().is_none() => None,
        Some(_) => (distinct > 0).then_some(distinct),
        None => count.map(|_| distinct),
    };

    if count != expected {
        errs.push(format!(
            "{ctx}: distinct count {count:?}, expected {expected:?}"
        ));
    }
}

/// The levels of every leaf column of `file`, over all row groups.
pub fn file_levels(file: &Bytes) -> Vec<ChunkLevels> {
    let metadata = read_metadata(file);
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let columns = metadata.file_metadata().schema_descr().num_columns();
    let mut out = vec![ChunkLevels::default(); columns];
    for (rg_idx, rg) in metadata.row_groups().iter().enumerate() {
        for (c, all) in out.iter_mut().enumerate() {
            let l = chunk_levels(&reader, rg_idx, c, rg.num_rows() as usize);
            all.vals.extend(l.vals);
            all.defs.extend(l.defs);
            all.reps.extend(l.reps);
        }
    }

    out
}

/// The counts of each level of `levels`, up to `max`.
fn level_counts(levels: &[i16], max: i16) -> Vec<i64> {
    let mut out = vec![0; max as usize + 1];
    for &l in levels {
        out[l as usize] += 1;
    }
    out
}

pub struct PageInfo {
    pub page_type: PageType,
    pub encoding: Encoding,
    pub num_values: u32,
    pub statistics: Option<Statistics>,
    /// The values and `is_sorted` flag of a dictionary page.
    pub dictionary: Option<(Bytes, bool)>,
    /// The decompressed body.
    pub buf: Bytes,
}

pub fn pages(reader: &SerializedFileReader<Bytes>, rg: usize, col: usize) -> Vec<PageInfo> {
    let rgr = reader.get_row_group(rg).unwrap();
    let mut pr = rgr.get_column_page_reader(col).unwrap();
    let mut out = vec![];
    while let Some(page) = pr.get_next_page().unwrap() {
        out.push(match page {
            Page::DataPage {
                buf,
                num_values,
                encoding,
                statistics,
                ..
            } => PageInfo {
                page_type: PageType::DATA_PAGE,
                encoding,
                num_values,
                statistics,
                dictionary: None,
                buf,
            },
            Page::DataPageV2 {
                buf,
                num_values,
                encoding,
                statistics,
                ..
            } => PageInfo {
                page_type: PageType::DATA_PAGE_V2,
                encoding,
                num_values,
                statistics,
                dictionary: None,
                buf,
            },
            Page::DictionaryPage {
                buf,
                num_values,
                encoding,
                is_sorted,
            } => PageInfo {
                page_type: PageType::DICTIONARY_PAGE,
                encoding,
                num_values,
                statistics: None,
                dictionary: Some((buf.clone(), is_sorted)),
                buf,
            },
        });
    }

    out
}

/// Checks that `min`/`max` bound the values; with `exact`, that they equal
/// the extremes. Returns error strings.
fn check_bounds(
    ctx: &str,
    vals: &[Option<Val>],
    min: Option<&Val>,
    max: Option<&Val>,
    exact: (bool, bool),
    errs: &mut Vec<String>,
) {
    let non_null: Vec<&Val> = vals.iter().flatten().collect();
    let non_nan: Vec<&Val> = non_null.iter().copied().filter(|v| !v.nan).collect();
    let pool = if non_nan.is_empty() {
        &non_null
    } else {
        &non_nan
    };

    let actual_min = pool.iter().map(|v| &v.key).min();
    let actual_max = pool.iter().map(|v| &v.key).max();

    if let Some(min) = min {
        if min.nan && !non_nan.is_empty() {
            errs.push(format!("{ctx}: NaN min while non-NaN values exist"));
        }

        if let Some(a) = actual_min
            && &min.key > a
        {
            errs.push(format!("{ctx}: min {:?} > actual min {:?}", min.key, a));
        }

        if exact.0
            && let Some(a) = actual_min
            && &min.key != a
        {
            errs.push(format!(
                "{ctx}: exact min {:?} != actual min {:?}",
                min.key, a
            ));
        }

        if non_null.is_empty() {
            errs.push(format!("{ctx}: min present but no non-null values"));
        }
    }

    if let Some(max) = max {
        if max.nan && !non_nan.is_empty() {
            errs.push(format!("{ctx}: NaN max while non-NaN values exist"));
        }

        if let Some(a) = actual_max
            && &max.key < a
        {
            errs.push(format!("{ctx}: max {:?} < actual max {:?}", max.key, a));
        }

        if exact.1
            && let Some(a) = actual_max
            && &max.key != a
        {
            errs.push(format!(
                "{ctx}: exact max {:?} != actual max {:?}",
                max.key, a
            ));
        }
    }
}

fn nulls(vals: &[Option<Val>]) -> usize {
    vals.iter().filter(|v| v.is_none()).count()
}

fn nans(vals: &[Option<Val>]) -> usize {
    vals.iter().flatten().filter(|v| v.nan).count()
}

fn byte_len(vals: &[Option<Val>]) -> i64 {
    vals.iter()
        .flatten()
        .map(|v| match &v.key {
            Key::Bytes(b) => b.len() as i64,
            Key::Num(_) => 0,
        })
        .sum()
}

fn check_statistics(
    ctx: &str,
    descr: &ColumnDescriptor,
    stats: &Statistics,
    vals: &[Option<Val>],
    errs: &mut Vec<String>,
) {
    if let Some(n) = stats.null_count_opt()
        && n as usize != nulls(vals)
    {
        errs.push(format!("{ctx}: null_count {n} != {}", nulls(vals)));
    }

    if is_float(descr) {
        match stats.nan_count_opt() {
            Some(n) if n as usize != nans(vals) => {
                errs.push(format!("{ctx}: nan_count {n} != {}", nans(vals)))
            }
            _ => {}
        }
    }

    let min = stats.min_bytes_opt().map(|b| parse(descr, b));
    let max = stats.max_bytes_opt().map(|b| parse(descr, b));
    let (min, max) = match (min.transpose(), max.transpose()) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            errs.push(format!("{ctx}: {e}"));
            return;
        }
    };

    if min.is_some() != max.is_some() {
        errs.push(format!("{ctx}: only one of min/max"));
    }

    if unordered(descr) {
        if min.is_some() || max.is_some() {
            errs.push(format!("{ctx}: min/max of a column without order"));
        }
        if stats.min_is_exact() || stats.max_is_exact() {
            errs.push(format!(
                "{ctx}: min/max exactness set on a column without order"
            ));
        }
        return;
    }

    if min.is_none() && vals.iter().any(Option::is_some) {
        errs.push(format!("{ctx}: INFO no min/max although non-null values"));
    }

    check_bounds(
        ctx,
        vals,
        min.as_ref(),
        max.as_ref(),
        (stats.min_is_exact(), stats.max_is_exact()),
        errs,
    );
}

/// The entries of a PLAIN-encoded dictionary page.
pub fn dictionary_entries(descr: &ColumnDescriptor, mut buf: &[u8]) -> Result<Vec<Val>, String> {
    let width = match descr.physical_type() {
        PhysicalType::INT32 | PhysicalType::FLOAT => Some(4),
        PhysicalType::INT64 | PhysicalType::DOUBLE => Some(8),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => Some(descr.type_length() as usize),
        PhysicalType::BYTE_ARRAY => None,
        t @ (PhysicalType::BOOLEAN | PhysicalType::INT96) => {
            return Err(format!("unexpected physical type {t}"));
        }
    };

    let mut out = vec![];
    while !buf.is_empty() {
        let len = match width {
            Some(w) => w,
            None => {
                let len = buf.get(..4).ok_or("truncated dictionary value length")?;
                buf = &buf[4..];
                u32::from_le_bytes(len.try_into().unwrap()) as usize
            }
        };

        let value = buf.get(..len).ok_or("truncated dictionary value")?;
        out.push(parse(descr, value)?);
        buf = &buf[len..];
    }

    Ok(out)
}

/// The encodings of values of `physical` type other than the dictionary.
pub fn value_encodings(physical: PhysicalType) -> &'static [Encoding] {
    match physical {
        PhysicalType::BOOLEAN => &[Encoding::PLAIN, Encoding::RLE],
        PhysicalType::INT32 | PhysicalType::INT64 => &[
            Encoding::PLAIN,
            Encoding::DELTA_BINARY_PACKED,
            Encoding::BYTE_STREAM_SPLIT,
        ],
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            &[Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT]
        }
        PhysicalType::INT96 => &[Encoding::PLAIN],
        PhysicalType::BYTE_ARRAY => &[
            Encoding::PLAIN,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ],
        PhysicalType::FIXED_LEN_BYTE_ARRAY => &[
            Encoding::PLAIN,
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::BYTE_STREAM_SPLIT,
        ],
    }
}

/// The encoding `par1`'s writer gives data pages of `descr` that do not use
/// the dictionary under `props`: the explicit override, or `PLAIN`.
pub fn fallback_encoding(descr: &ColumnDescriptor, props: &WriteOptions) -> Encoding {
    props
        .column_encoding(&native_path(descr.path()))
        .map(encoding_to_parquet)
        .unwrap_or(Encoding::PLAIN)
}

/// Checks the dictionary page, if any, and which data pages use it: the
/// dictionary has distinct entries, exactly the values of the
/// dictionary-encoded pages, and no page after one in another encoding uses
/// it. The other pages are all in one encoding valid for the type,
/// `fallback` if given.
fn check_dictionary(
    ctx: &str,
    descr: &ColumnDescriptor,
    pages: &[PageInfo],
    data_pages: &[(&PageInfo, std::ops::Range<usize>)],
    vals: &[Option<Val>],
    fallback: Option<Encoding>,
    errs: &mut Vec<String>,
) {
    let mut fallback_seen: Option<Encoding> = None;
    let mut used = BTreeSet::new();
    let valid = value_encodings(descr.physical_type());

    for (i, (p, r)) in data_pages.iter().enumerate() {
        match p.encoding {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                if let Some(f) = fallback_seen {
                    errs.push(format!(
                        "{ctx}: page {i} uses the dictionary after a {f} page"
                    ));
                }

                used.extend(vals[r.clone()].iter().flatten().map(|v| v.key.clone()));
            }
            e if valid.contains(&e) && fallback.is_none_or(|f| f == e) => {
                if fallback_seen.is_some_and(|f| f != e) {
                    errs.push(format!("{ctx}: page {i} is {e} after other encodings"));
                }
                fallback_seen = Some(e);
            }
            e => errs.push(format!(
                "{ctx}: page {i} has unexpected encoding {e}, expected {fallback:?}"
            )),
        }
    }

    let Some(dict) = pages
        .first()
        .filter(|p| p.page_type == PageType::DICTIONARY_PAGE)
    else {
        return;
    };

    if !matches!(dict.encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY) {
        errs.push(format!("{ctx}: dictionary page encoding {}", dict.encoding));
    }

    let (buf, is_sorted) = dict.dictionary.as_ref().unwrap();
    let entries = match dictionary_entries(descr, buf) {
        Ok(e) => e,
        Err(e) => {
            errs.push(format!("{ctx}: dictionary page: {e}"));
            return;
        }
    };

    if entries.len() != dict.num_values as usize {
        errs.push(format!(
            "{ctx}: dictionary page num_values {} but {} entries",
            dict.num_values,
            entries.len()
        ));
    }

    let keys: Vec<&Key> = entries.iter().map(|v| &v.key).collect();
    let distinct: BTreeSet<Key> = keys.iter().map(|&k| k.clone()).collect();

    if distinct.len() != keys.len() {
        errs.push(format!(
            "{ctx}: dictionary has {} entries but {} distinct values",
            keys.len(),
            distinct.len()
        ));
    }

    if *is_sorted && keys.windows(2).any(|w| w[0] > w[1]) {
        errs.push(format!("{ctx}: dictionary page claims to be sorted"));
    }

    if distinct != used {
        let unused = distinct.difference(&used).count();
        let missing = used.difference(&distinct).count();
        errs.push(format!(
            "{ctx}: {unused} dictionary entries unused, {missing} values of dictionary pages not in it"
        ));
    }
}

fn column_index_minmax(
    descr: &ColumnDescriptor,
    index: &ColumnIndexMetaData,
    i: usize,
) -> Result<(Option<Val>, Option<Val>), String> {
    macro_rules! prim {
        ($idx:expr) => {{
            let min = $idx.min_value(i).map(|v| v.to_le_bytes().to_vec());
            let max = $idx.max_value(i).map(|v| v.to_le_bytes().to_vec());
            (min, max)
        }};
    }

    let (min, max) = match index {
        ColumnIndexMetaData::INT32(x) => prim!(x),
        ColumnIndexMetaData::INT64(x) => prim!(x),
        ColumnIndexMetaData::FLOAT(x) => prim!(x),
        ColumnIndexMetaData::DOUBLE(x) => prim!(x),
        ColumnIndexMetaData::BYTE_ARRAY(x) => (
            x.min_value(i).map(<[u8]>::to_vec),
            x.max_value(i).map(<[u8]>::to_vec),
        ),
        ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(x) => (
            x.min_value(i).map(<[u8]>::to_vec),
            x.max_value(i).map(<[u8]>::to_vec),
        ),
        ColumnIndexMetaData::BOOLEAN(x) => (
            x.min_value(i).map(|v| vec![u8::from(*v)]),
            x.max_value(i).map(|v| vec![u8::from(*v)]),
        ),
        ColumnIndexMetaData::INT96(_) => return Err("unexpected column index type".into()),
    };

    Ok((
        min.map(|b| parse(descr, &b)).transpose()?,
        max.map(|b| parse(descr, &b)).transpose()?,
    ))
}

/// Checks the stored pages of a chunk: their headers against the chunk
/// metadata, the offset index, the pages `parquet` decoded and `props`.
#[expect(clippy::too_many_arguments, reason = "the parts of one chunk")]
fn check_stored_pages(
    ctx: &str,
    file: &Bytes,
    col: &parquet::file::metadata::ColumnChunkMetaData,
    pages: &[PageInfo],
    ranges: &[std::ops::Range<usize>],
    levels: &ChunkLevels,
    offset_index: Option<&parquet::file::page_index::offset_index::OffsetIndexMetaData>,
    props: Option<&WriteOptions>,
    errs: &mut Vec<String>,
) {
    let stored = match raw::chunk_pages(file, col) {
        Ok(p) => p,
        Err(e) => {
            errs.push(format!("{ctx}: {e}"));
            return;
        }
    };

    if stored.len() != pages.len() {
        errs.push(format!(
            "{ctx}: {} stored pages, {} decoded",
            stored.len(),
            pages.len()
        ));
        return;
    }

    let descr = col.column_descr();
    let codec = col.compression();
    let mut threshold = None;

    if let Some(props) = props {
        let path = native_path(descr.path());

        // Files do not record the level
        let kind = std::mem::discriminant::<Compression>;
        let want_codec = compression_to_parquet(props.column_compression(&path)).unwrap();

        if kind(&codec) != kind(&want_codec) {
            errs.push(format!("{ctx}: codec {codec}, properties {want_codec}"));
        }

        threshold = Some(props.column_page_v2_compression_ratio_threshold(&path));
        let version = props.column_data_page_version(&path);
        let expected = match version {
            DataPageVersion::V1 => raw::DATA_PAGE,
            DataPageVersion::V2 => raw::DATA_PAGE_V2,
        };

        if let Some(p) = stored
            .iter()
            .find(|p| p.page_type != raw::DICTIONARY_PAGE && p.page_type != expected)
        {
            errs.push(format!(
                "{ctx}: page type {} under {version:?}",
                p.page_type
            ));
        }
    }

    let compressed: usize = stored.iter().map(raw::RawPage::len).sum();
    let uncompressed: usize = stored.iter().map(|p| p.header_len + p.uncompressed).sum();

    if compressed as i64 != col.compressed_size() {
        errs.push(format!(
            "{ctx}: pages take {compressed} bytes, total_compressed_size {}",
            col.compressed_size()
        ));
    }

    if uncompressed as i64 != col.uncompressed_size() {
        errs.push(format!(
            "{ctx}: pages hold {uncompressed} bytes, total_uncompressed_size {}",
            col.uncompressed_size()
        ));
    }

    let mut data = 0;
    for (i, (s, p)) in stored.iter().zip(pages).enumerate() {
        let pctx = format!("{ctx} stored page {i}");
        let page_type = match p.page_type {
            PageType::DATA_PAGE => raw::DATA_PAGE,
            PageType::DATA_PAGE_V2 => raw::DATA_PAGE_V2,
            _ => raw::DICTIONARY_PAGE,
        };

        if s.page_type != page_type {
            errs.push(format!("{pctx}: type {} != {:?}", s.page_type, p.page_type));
            continue;
        }

        if s.crc.is_some() {
            errs.push(format!(
                "{pctx}: has a CRC, which the reference never writes"
            ));
        }

        if p.buf.len() != s.uncompressed {
            errs.push(format!(
                "{pctx}: decompressed to {} bytes, uncompressed_page_size {}",
                p.buf.len(),
                s.uncompressed
            ));
        }

        if codec == Compression::UNCOMPRESSED && (s.compressed != s.uncompressed || s.body != p.buf)
        {
            errs.push(format!(
                "{pctx}: uncompressed codec but stored body differs"
            ));
        }

        if s.page_type == raw::DICTIONARY_PAGE {
            if s.v2.is_some() {
                errs.push(format!("{pctx}: dictionary page with a v2 header"));
            }
            continue;
        }

        let range = ranges[data].clone();

        if let Some(index) = offset_index
            && let Some(location) = index.page_locations.get(data)
            && (location.offset as u64 != s.offset
                || location.compressed_page_size as usize != s.len())
        {
            errs.push(format!(
                "{pctx}: offset index {}+{}, stored at {}+{}",
                location.offset,
                location.compressed_page_size,
                s.offset,
                s.len()
            ));
        }

        if data == 0 && col.data_page_offset() as u64 != s.offset {
            errs.push(format!(
                "{pctx}: data_page_offset {}, first data page at {}",
                col.data_page_offset(),
                s.offset
            ));
        }

        data += 1;
        let Some(v2) = s.v2 else {
            if s.page_type == raw::DATA_PAGE_V2 {
                errs.push(format!("{pctx}: no v2 header"));
            }
            continue;
        };

        let page_nulls = nulls(&levels.vals[range.clone()]) as i32;
        let num_levels = range.len() as i32;
        let rows = levels.rows_in(range.clone()) as i32;

        if (v2.num_values, v2.num_rows, v2.num_nulls) != (num_levels, rows, page_nulls) {
            errs.push(format!(
                "{pctx}: values {}, rows {}, nulls {}; actual {num_levels} levels, {rows} rows, {page_nulls} nulls",
                v2.num_values, v2.num_rows, v2.num_nulls
            ));
        }

        if v2.encoding != p.encoding as i32 {
            errs.push(format!(
                "{pctx}: v2 encoding {} != {}",
                v2.encoding, p.encoding
            ));
        }

        if (descr.max_rep_level() == 0 && v2.rep_len != 0)
            || (descr.max_def_level() == 0 && v2.def_len != 0)
        {
            errs.push(format!(
                "{pctx}: level lengths {} and {}",
                v2.def_len, v2.rep_len
            ));
        }

        let levels = (v2.def_len + v2.rep_len) as usize;

        if levels > s.compressed || levels > p.buf.len() || s.body[..levels] != p.buf[..levels] {
            errs.push(format!("{pctx}: levels compressed or longer than the page"));
            continue;
        }

        if !v2.is_compressed && s.body != p.buf {
            errs.push(format!("{pctx}: not compressed but stored body differs"));
        }

        if v2.is_compressed && codec == Compression::UNCOMPRESSED {
            errs.push(format!("{pctx}: compressed without a codec"));
        }

        if let Some(threshold) = threshold
            && v2.is_compressed
            && ((s.compressed - levels) as f64) >= s.uncompressed as f64 * threshold
        {
            errs.push(format!(
                "{pctx}: compressed values {} kept over the threshold of {} bytes",
                s.compressed - levels,
                s.uncompressed
            ));
        }
    }
}

pub fn read_metadata(file: &Bytes) -> ParquetMetaData {
    ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(file)
        .unwrap()
}

/// Checks every piece of metadata of `file` against its contents.
pub fn check_file(file: &Bytes) -> Vec<String> {
    check_file_with(file, None)
}

/// The errors of [`check_file_with`] that are failures, not `INFO`.
pub fn failures(file: &Bytes, props: Option<&WriteOptions>) -> Vec<String> {
    check_file_with(file, props)
        .into_iter()
        .filter(|e| !e.contains("INFO"))
        .collect()
}

/// [`check_file`], and that the file follows `props`: no dictionary where
/// it is disabled and no data page over its row count limit.
pub fn check_file_with(file: &Bytes, props: Option<&WriteOptions>) -> Vec<String> {
    let mut errs = vec![];
    let metadata = read_metadata(file);
    let reader = SerializedFileReader::new(file.clone()).unwrap();
    let mut total_rows = 0;
    for (rg_idx, rg) in metadata.row_groups().iter().enumerate() {
        total_rows += rg.num_rows();
        let rows = rg.num_rows() as usize;
        let page_index = metadata.page_index_for_row_group(rg_idx);
        let mut total_byte_size = 0;
        for (c, col) in rg.columns().iter().enumerate() {
            total_byte_size += col.uncompressed_size();
            let descr = col.column_descr();
            let ctx = format!("rg {rg_idx} col {c} ({})", descr.path());
            let levels = chunk_levels(&reader, rg_idx, c, rows);
            let vals = &levels.vals;
            let num_levels = vals.len();

            if levels.rows_in(0..num_levels) != rows {
                errs.push(format!(
                    "{ctx}: {} rows in the levels != {rows} rows",
                    levels.rows_in(0..num_levels)
                ));
                continue;
            }

            if num_levels > 0 && !levels.row_start(0) {
                errs.push(format!("{ctx}: levels do not start a row"));
            }

            if col.num_values() as usize != num_levels {
                errs.push(format!(
                    "{ctx}: num_values {} != {num_levels} levels",
                    col.num_values()
                ));
            }

            // pages
            let pages = pages(&reader, rg_idx, c);
            let data_pages: Vec<&PageInfo> = pages
                .iter()
                .filter(|p| p.page_type != PageType::DICTIONARY_PAGE)
                .collect();

            let dict_pages = pages.len() - data_pages.len();

            if dict_pages > 1
                || (dict_pages == 1 && pages[0].page_type != PageType::DICTIONARY_PAGE)
            {
                errs.push(format!("{ctx}: dictionary page not first or repeated"));
            }

            if (dict_pages == 1) != col.dictionary_page_offset().is_some() {
                errs.push(format!(
                    "{ctx}: dictionary page present={} but dictionary_page_offset={:?}",
                    dict_pages == 1,
                    col.dictionary_page_offset()
                ));
            }

            let has_dict = dict_pages == 1;

            if let Some(props) = props {
                let path = native_path(descr.path());
                if has_dict && !props.column_dictionary(&path) {
                    errs.push(format!("{ctx}: dictionary page although disabled"));
                }
            }

            for p in &data_pages {
                if p.encoding == Encoding::RLE_DICTIONARY && !has_dict {
                    errs.push(format!("{ctx}: dictionary-encoded page without dictionary"));
                }

                if !col.encodings_mask().is_set(p.encoding) {
                    errs.push(format!(
                        "{ctx}: page encoding {} missing from mask",
                        p.encoding
                    ));
                }
            }

            if let Some(es) = col.page_encoding_stats() {
                let mut actual: Vec<(PageType, Encoding, i32)> = vec![];
                for p in &pages {
                    match actual
                        .iter_mut()
                        .find(|(t, e, _)| *t == p.page_type && *e == p.encoding)
                    {
                        Some(x) => x.2 += 1,
                        None => actual.push((p.page_type, p.encoding, 1)),
                    }
                }

                let mut meta: Vec<(PageType, Encoding, i32)> = es
                    .iter()
                    .map(|s| (s.page_type, s.encoding, s.count))
                    .collect();

                let key = |x: &(PageType, Encoding, i32)| (x.0 as i32, x.1 as i32);
                actual.sort_by_key(key);
                meta.sort_by_key(key);

                if actual != meta {
                    errs.push(format!(
                        "{ctx}: page encoding stats {meta:?} != actual {actual:?}"
                    ));
                }
            }

            // page ranges
            let mut ranges = vec![];
            let mut start = 0usize;
            for p in &data_pages {
                let end = start + p.num_values as usize;
                ranges.push(start..end);
                start = end;
            }

            if start != num_levels {
                errs.push(format!(
                    "{ctx}: pages hold {start} levels, chunk {num_levels}"
                ));
                continue;
            }

            for (i, r) in ranges.iter().enumerate() {
                if r.is_empty() || !levels.row_start(r.start) {
                    errs.push(format!("{ctx}: page {i} does not start a row"));
                }
            }

            if let Some(props) = props {
                let limit = props.column_data_page_rows(&native_path(descr.path()));

                for (i, r) in ranges.iter().enumerate() {
                    let page_rows = levels.rows_in(r.clone());

                    if page_rows > limit.max(1) {
                        errs.push(format!(
                            "{ctx}: page {i} has {page_rows} rows, limit {limit}"
                        ));
                    }
                }
            }

            let paged: Vec<_> = data_pages
                .iter()
                .copied()
                .zip(ranges.iter().cloned())
                .collect();

            let fallback = props.map(|p| fallback_encoding(descr, p));
            check_dictionary(&ctx, descr, &pages, &paged, vals, fallback, &mut errs);
            let plain = chunk_plain_values(&reader, rg_idx, c, rows);

            if plain.len() != vals.iter().filter(|v| v.is_some()).count() {
                errs.push(format!(
                    "{ctx}: {} values read for bloom filters",
                    plain.len()
                ));
            }

            check_bloom_filter(&ctx, file, col, &data_pages, &plain, props, &mut errs);
            check_distinct_count(&ctx, col, &plain, props, &mut errs);
            check_geospatial_statistics(&ctx, descr, col, &plain, props, &mut errs);
            check_stored_pages(
                &ctx,
                file,
                col,
                &pages,
                &ranges,
                &levels,
                page_index.offset_index(c),
                props,
                &mut errs,
            );

            if let Some(offset) = col.dictionary_page_offset()
                && (offset != col.byte_range().0 as i64 || offset >= col.data_page_offset())
            {
                errs.push(format!(
                    "{ctx}: dictionary page offset {offset}, chunk starts at {}, data pages at {}",
                    col.byte_range().0,
                    col.data_page_offset()
                ));
            }

            for (i, (p, r)) in data_pages.iter().zip(&ranges).enumerate() {
                if let Some(s) = &p.statistics {
                    check_statistics(
                        &format!("{ctx} page {i} header"),
                        descr,
                        s,
                        &vals[r.clone()],
                        &mut errs,
                    );
                }
            }

            // chunk statistics
            if let Some(s) = col.statistics() {
                check_statistics(&format!("{ctx} chunk"), descr, s, vals, &mut errs);
            }

            let (max_def, max_rep) = (descr.max_def_level(), descr.max_rep_level());

            if let Some(h) = col.definition_level_histogram() {
                let expect = level_counts(&levels.defs, max_def);

                if h.values() != expect.as_slice() {
                    errs.push(format!(
                        "{ctx}: def histogram {:?} != {expect:?}",
                        h.values()
                    ));
                }

                if max_def == 0 {
                    errs.push(format!("{ctx}: def histogram on required column"));
                }
            }

            if let Some(h) = col.repetition_level_histogram() {
                let expect = level_counts(&levels.reps, max_rep);

                if h.values() != expect.as_slice() {
                    errs.push(format!(
                        "{ctx}: rep histogram {:?} != {expect:?}",
                        h.values()
                    ));
                }

                if max_rep == 0 {
                    errs.push(format!("{ctx}: rep histogram without repetition"));
                }
            }

            if let Some(props) = props {
                let want =
                    props.column_statistics(&native_path(descr.path())) != StatisticsLevel::None;
                let has = (
                    col.definition_level_histogram().is_some(),
                    col.repetition_level_histogram().is_some(),
                );

                if has != (want && max_def > 0, want && max_rep > 0) {
                    errs.push(format!("{ctx}: level histograms present {has:?}"));
                }
            }

            if descr.physical_type() == PhysicalType::BYTE_ARRAY {
                if let Some(u) = col.unencoded_byte_array_data_bytes()
                    && u != byte_len(vals)
                {
                    errs.push(format!("{ctx}: unencoded bytes {u} != {}", byte_len(vals)));
                }
            } else if col.unencoded_byte_array_data_bytes().is_some() {
                errs.push(format!("{ctx}: unencoded bytes on non-byte-array"));
            }

            // offset index
            if let Some(oi) = page_index.offset_index(c) {
                let locs = &oi.page_locations;

                if locs.len() != data_pages.len() {
                    errs.push(format!(
                        "{ctx}: offset index {} pages, file {}",
                        locs.len(),
                        data_pages.len()
                    ));
                } else {
                    for (i, (l, r)) in locs.iter().zip(&ranges).enumerate() {
                        let first_row = levels.rows_in(0..r.start);

                        if l.first_row_index as usize != first_row {
                            errs.push(format!(
                                "{ctx}: page {i} first_row_index {} != {first_row}",
                                l.first_row_index
                            ));
                        }
                    }

                    if let Some(u) = &oi.unencoded_byte_array_data_bytes {
                        for (i, (u, r)) in u.iter().zip(&ranges).enumerate() {
                            if *u != byte_len(&vals[r.clone()]) {
                                errs.push(format!("{ctx}: page {i} unencoded bytes {u}"));
                            }
                        }

                        if u.len() != ranges.len() {
                            errs.push(format!("{ctx}: unencoded bytes list length"));
                        }
                    }
                }
            }

            // column index
            if let Some(ci) = page_index.column_index(c) {
                if is_geospatial(descr) {
                    errs.push(format!("{ctx}: column index on geospatial column"));
                    continue;
                }
                if unordered(descr)
                    && ranges
                        .iter()
                        .any(|r| vals[r.clone()].iter().any(Option::is_some))
                {
                    errs.push(format!("{ctx}: column index of a column without order"));
                    continue;
                }

                if ci.num_pages() as usize != ranges.len() {
                    errs.push(format!("{ctx}: column index pages {}", ci.num_pages()));
                    continue;
                }

                // The stored min and max of each non-null page, and its values'
                let mut non_null_pages: Vec<(Val, Val)> = vec![];
                for (i, r) in ranges.iter().enumerate() {
                    let pv = &vals[r.clone()];
                    let pctx = format!("{ctx} page {i} column index");
                    let all_null = pv.iter().all(Option::is_none);

                    if ci.is_null_page(i) != all_null {
                        errs.push(format!(
                            "{pctx}: null_page {} but all_null {all_null}",
                            ci.is_null_page(i)
                        ));
                    }

                    if let Some(n) = ci.null_count(i)
                        && n as usize != nulls(pv)
                    {
                        errs.push(format!("{pctx}: null count {n} != {}", nulls(pv)));
                    }

                    if let Some(n) = ci.nan_count(i)
                        && n as usize != nans(pv)
                    {
                        errs.push(format!("{pctx}: nan count {n} != {}", nans(pv)));
                    }

                    if let Some(h) = ci.definition_level_histogram(i) {
                        let expect = level_counts(&levels.defs[r.clone()], max_def);
                        if h != expect.as_slice() {
                            errs.push(format!("{pctx}: def histogram {h:?} != {expect:?}"));
                        }
                    }

                    if let Some(h) = ci.repetition_level_histogram(i) {
                        let expect = level_counts(&levels.reps[r.clone()], max_rep);
                        if h != expect.as_slice() {
                            errs.push(format!("{pctx}: rep histogram {h:?} != {expect:?}"));
                        }
                    }

                    if ci.is_null_page(i) {
                        continue;
                    }

                    match column_index_minmax(descr, ci, i) {
                        Ok((Some(min), Some(max))) => {
                            check_bounds(
                                &pctx,
                                pv,
                                Some(&min),
                                Some(&max),
                                (false, false),
                                &mut errs,
                            );
                            non_null_pages.push((min, max));
                        }
                        Ok(_) => errs.push(format!("{pctx}: non-null page without min/max")),
                        Err(e) => errs.push(format!("{pctx}: {e}")),
                    }
                }

                let order = ci.get_boundary_order().unwrap();
                let holds = |a: (&Key, &Key), b: (&Key, &Key)| match order {
                    BoundaryOrder::ASCENDING => a.0 <= b.0 && a.1 <= b.1,
                    BoundaryOrder::DESCENDING => a.0 >= b.0 && a.1 >= b.1,
                    BoundaryOrder::UNORDERED => true,
                };

                for w in non_null_pages.windows(2) {
                    let (a, b) = (&w[0], &w[1]);

                    if holds((&a.0.key, &a.1.key), (&b.0.key, &b.1.key)) {
                        continue;
                    }

                    errs.push(format!(
                        "{ctx}: boundary order {order:?} violated: {:?}..{:?} then {:?}..{:?}",
                        a.0.key, a.1.key, b.0.key, b.1.key
                    ));
                }
            }
        }

        if rg.total_byte_size() != total_byte_size {
            errs.push(format!(
                "rg {rg_idx}: total_byte_size {} != sum {}",
                rg.total_byte_size(),
                total_byte_size
            ));
        }
    }

    if metadata.file_metadata().num_rows() != total_rows {
        errs.push("file num_rows mismatch".into());
    }

    errs
}
