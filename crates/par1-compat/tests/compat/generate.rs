//! Random schemas and file metadata, laid out as the bytes of a file tail
//! the native serializers write, and the reader's view of them.

use std::sync::Arc;

use bytes::Bytes;
use par1_compat::schema_descriptor_from_parquet;
use par1_format::bloom_filter::Sbbf;
use par1_format::metadata::{
    ColumnChunkMetaData, ColumnIndex, ColumnIndexBuilder, FileMetaData, KeyValue, LevelHistogram,
    OffsetIndex, OffsetIndexBuilder, PageEncodingStats, PageIndexes, ParquetMetaData,
    RowGroupMetaData, SortingColumn, encode_column_index, encode_footer, encode_offset_index,
};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::statistics::{MinMaxEncoding, StatValue, Statistics};
use par1_format::types::{
    BoundaryOrder, ColumnOrder, CompressionCodec, Encoding, EncodingMask, PageType, PhysicalType,
    SortOrder,
};
use parquet::basic as pq;
use parquet::schema::types as pqt;

/// SplitMix64: a small deterministic generator for the sweeps.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// True with probability `percent` / 100.
    pub fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    /// An `i64` of a random magnitude, at most 2^50 in absolute value so
    /// that `parquet`'s sums do not overflow.
    pub fn i64(&mut self) -> i64 {
        let bits = self.below(51) as u32;
        let v = (self.next() >> (64 - bits.max(1))) as i64;
        if self.chance(20) { -v } else { v }
    }

    pub fn i32(&mut self) -> i32 {
        match self.below(4) {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => self.i64() as i32,
        }
    }

    /// A count, including ones that do not fit an `i64`.
    pub fn count(&mut self) -> Option<u64> {
        match self.below(5) {
            0 => None,
            1 => Some(0),
            2 => Some(u64::MAX),
            3 => Some(i64::MAX as u64 + 1),
            _ => Some(self.next() >> self.below(64)),
        }
    }
}

/// A leaf: physical type, logical type, converted type, length, precision
/// and scale.
pub type Leaf = (
    pq::Type,
    Option<pq::LogicalType>,
    pq::ConvertedType,
    i32,
    i32,
    i32,
);

pub fn leaf_templates() -> Vec<Leaf> {
    use pq::ConvertedType as C;
    use pq::LogicalType as L;
    use pq::TimeUnit as U;
    use pq::Type as T;
    vec![
        (T::BOOLEAN, None, C::NONE, -1, -1, -1),
        (T::INT32, None, C::NONE, -1, -1, -1),
        (T::INT32, Some(L::integer(8, true)), C::NONE, -1, -1, -1),
        (T::INT32, Some(L::integer(16, false)), C::NONE, -1, -1, -1),
        (T::INT32, Some(L::Date), C::NONE, -1, -1, -1),
        (T::INT32, Some(L::decimal(2, 9)), C::NONE, -1, 9, 2),
        (T::INT32, None, C::INT_8, -1, -1, -1),
        (T::INT32, None, C::UINT_32, -1, -1, -1),
        (T::INT32, None, C::DECIMAL, -1, 5, 1),
        (
            T::INT32,
            Some(L::time(true, U::MILLIS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (T::INT64, None, C::NONE, -1, -1, -1),
        (
            T::INT64,
            Some(L::timestamp(true, U::MICROS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (
            T::INT64,
            Some(L::timestamp(false, U::NANOS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (
            T::INT64,
            Some(L::time(false, U::NANOS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (T::INT64, Some(L::integer(64, false)), C::NONE, -1, -1, -1),
        (T::INT64, Some(L::decimal(4, 18)), C::NONE, -1, 18, 4),
        (T::INT64, None, C::TIMESTAMP_MILLIS, -1, -1, -1),
        (T::INT96, None, C::NONE, -1, -1, -1),
        (T::FLOAT, None, C::NONE, -1, -1, -1),
        (T::DOUBLE, None, C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, None, C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::String), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Json), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Bson), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Enum), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, None, C::UTF8, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Unknown), C::NONE, -1, -1, -1),
        (
            T::BYTE_ARRAY,
            Some(L::geometry(Some("srid:4326".to_string()))),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (
            T::BYTE_ARRAY,
            Some(L::geography(
                None,
                Some(pq::EdgeInterpolationAlgorithm::KARNEY),
            )),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (T::BYTE_ARRAY, Some(L::decimal(0, 30)), C::NONE, -1, 30, 0),
        (T::FIXED_LEN_BYTE_ARRAY, Some(L::Uuid), C::NONE, 16, -1, -1),
        (
            T::FIXED_LEN_BYTE_ARRAY,
            Some(L::Float16),
            C::NONE,
            2,
            -1,
            -1,
        ),
        (T::FIXED_LEN_BYTE_ARRAY, None, C::INTERVAL, 12, -1, -1),
        (
            T::FIXED_LEN_BYTE_ARRAY,
            Some(L::decimal(3, 20)),
            C::NONE,
            9,
            20,
            3,
        ),
        (T::FIXED_LEN_BYTE_ARRAY, None, C::NONE, 5, -1, -1),
        (T::FIXED_LEN_BYTE_ARRAY, None, C::NONE, 40, -1, -1),
    ]
}

pub fn build_leaf(
    name: &str,
    leaf: &Leaf,
    repetition: pq::Repetition,
    id: Option<i32>,
) -> pqt::Type {
    let (physical, logical, converted, length, precision, scale) = leaf.clone();
    pqt::Type::primitive_type_builder(name, physical)
        .with_repetition(repetition)
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_length(length)
        .with_precision(precision)
        .with_scale(scale)
        .with_id(id)
        .build()
        .unwrap()
}

/// A random tree of at most depth 4 under the root.
pub fn random_schema(rng: &mut Rng, max_fields: usize) -> pqt::Type {
    let templates = leaf_templates();
    let mut counter = 0;
    let fields = (0..1 + rng.below(max_fields))
        .map(|_| Arc::new(random_node(rng, &templates, 0, &mut counter)))
        .collect();
    pqt::Type::group_type_builder("schema")
        .with_fields(fields)
        .with_id(rng.chance(10).then_some(7))
        .build()
        .unwrap()
}

fn random_node(rng: &mut Rng, templates: &[Leaf], depth: usize, counter: &mut usize) -> pqt::Type {
    *counter += 1;
    let name = format!("f{counter}");
    let repetition = *rng.pick(&[
        pq::Repetition::REQUIRED,
        pq::Repetition::OPTIONAL,
        pq::Repetition::REPEATED,
    ]);
    let id = rng.chance(30).then(|| rng.i32());

    if depth >= 4 || rng.chance(55) {
        return build_leaf(&name, rng.pick(templates), repetition, id);
    }

    let fields = (0..rng.below(4))
        .map(|_| Arc::new(random_node(rng, templates, depth + 1, counter)))
        .collect();
    let (logical, converted) = match rng.below(8) {
        0 => (Some(pq::LogicalType::List), pq::ConvertedType::NONE),
        1 => (Some(pq::LogicalType::Map), pq::ConvertedType::NONE),
        2 => (None, pq::ConvertedType::MAP_KEY_VALUE),
        3 => (None, pq::ConvertedType::LIST),
        _ => (None, pq::ConvertedType::NONE),
    };
    pqt::Type::group_type_builder(&name)
        .with_repetition(repetition)
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_fields(fields)
        .with_id(id)
        .build()
        .unwrap()
}

/// A PLAIN-encoded value of type `t`; never a NaN, so that `parquet`'s
/// typed values compare equal.
pub fn random_value(rng: &mut Rng, t: PhysicalType, type_length: i32) -> Vec<u8> {
    match t {
        PhysicalType::BOOLEAN => vec![u8::from(rng.chance(50))],
        PhysicalType::INT32 => rng.bytes(4),
        PhysicalType::INT64 => rng.bytes(8),
        PhysicalType::FLOAT => loop {
            let b = rng.bytes(4);
            if !f32::from_le_bytes(b[..].try_into().unwrap()).is_nan() {
                break b;
            }
        },
        PhysicalType::DOUBLE => loop {
            let b = rng.bytes(8);
            if !f64::from_le_bytes(b[..].try_into().unwrap()).is_nan() {
                break b;
            }
        },
        PhysicalType::INT96 => rng.bytes(12),
        PhysicalType::BYTE_ARRAY => {
            let len = rng.below(40);
            rng.bytes(len)
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            let len = if rng.chance(80) {
                type_length.max(0) as usize
            } else {
                rng.below(20)
            };
            rng.bytes(len)
        }
    }
}

/// Statistics present, partial or inexact, with NaN counts and counts that
/// do not fit an `i64`. Deprecated statistics are backwards compatible, as
/// `Statistics::new` makes them.
pub fn random_stats(rng: &mut Rng, t: PhysicalType, type_length: i32) -> Statistics {
    let with_min_max = rng.chance(70);
    let min = (with_min_max || rng.chance(10)).then(|| random_value(rng, t, type_length));
    let max = (with_min_max || rng.chance(10)).then(|| random_value(rng, t, type_length));
    let encoding = if rng.chance(15) {
        MinMaxEncoding::DeprecatedOnly
    } else if rng.chance(40) {
        MinMaxEncoding::CurrentAndDeprecated
    } else {
        MinMaxEncoding::Current
    };
    Statistics::new(min.map(StatValue::from), max.map(StatValue::from))
        .with_distinct_count(rng.count())
        .with_null_count(rng.count())
        .with_min_max_encoding(encoding)
        .with_min_is_exact(rng.chance(80))
        .with_max_is_exact(rng.chance(80))
        .with_nan_count(rng.chance(30).then(|| rng.count()).flatten())
}

pub fn random_compression_codec(rng: &mut Rng) -> CompressionCodec {
    *rng.pick(CompressionCodec::VARIANTS)
}

/// A chunk without page index locations (the layout sets them) and with
/// `file_offset` 0, which `parquet`'s builders cannot set.
pub fn random_chunk(rng: &mut Rng, leaf: &ColumnDescriptor) -> ColumnChunkMetaData {
    let t = leaf.physical_type();
    let mut encodings = EncodingMask::default();
    for _ in 0..rng.below(5) {
        encodings.insert(*rng.pick(Encoding::VARIANTS));
    }
    let histogram = |rng: &mut Rng, max_level: i16| {
        rng.chance(50).then(|| {
            let len = if rng.chance(80) {
                max_level as usize + 1
            } else {
                1 + rng.below(5)
            };
            LevelHistogram::from((0..len).map(|_| rng.i64()).collect::<Vec<_>>())
        })
    };
    let mut c = ColumnChunkMetaData::default();
    c.set_file_path(rng.chance(5).then(|| "other.parquet".to_string()));
    c.set_file_offset(0);
    c.set_compression(random_compression_codec(rng));
    c.set_encodings(encodings);
    c.set_num_values(rng.i64());
    c.set_total_uncompressed_size(rng.i64());
    c.set_total_compressed_size(rng.i64());
    c.set_data_page_offset(rng.i64());
    c.set_index_page_offset(rng.chance(10).then(|| rng.i64()));
    c.set_dictionary_page_offset(rng.chance(40).then(|| rng.i64()));
    c.set_statistics(
        rng.chance(70)
            .then(|| random_stats(rng, t, leaf.type_length().unwrap_or(-1))),
    );
    c.set_encoding_stats(rng.chance(70).then(|| {
        (0..rng.below(5))
            .map(|_| {
                let page_type = *rng.pick(PageType::VARIANTS);
                let encoding = *rng.pick(Encoding::VARIANTS);
                PageEncodingStats::new(page_type, encoding, rng.i32())
            })
            .collect()
    }));
    c.set_bloom_filter_offset(rng.chance(20).then(|| rng.i64()));
    c.set_bloom_filter_length(rng.chance(20).then(|| rng.i32()));
    c.set_unencoded_byte_array_data_bytes(rng.chance(30).then(|| rng.i64()));
    c.set_repetition_level_histogram(histogram(rng, leaf.max_rep_level()));
    c.set_definition_level_histogram(histogram(rng, leaf.max_def_level()));
    c
}

/// A column index with null pages, NaN counts and histograms, or `None`
/// when it is made invalid.
pub fn random_column_index(
    rng: &mut Rng,
    t: PhysicalType,
    type_length: i32,
) -> Option<ColumnIndex> {
    let mut b = ColumnIndexBuilder::new(t);
    let nan_counts = rng.chance(60);
    let rep_len = rng.chance(40).then(|| 1 + rng.below(4));
    let def_len = rng.chance(50).then(|| 1 + rng.below(4));
    for _ in 0..rng.below(80) {
        let null_page = rng.chance(25);
        let (min, max) = if null_page && rng.chance(70) {
            (Vec::new(), Vec::new())
        } else {
            (
                random_value(rng, t, type_length),
                random_value(rng, t, type_length),
            )
        };
        let nan_count = nan_counts.then(|| rng.i64());
        b.append(null_page, &min, &max, Some(rng.i64()), nan_count);
        let rep = rep_len.map(|len| (0..len).map(|_| rng.i64()).collect::<Vec<_>>());
        let def = def_len.map(|len| (0..len).map(|_| rng.i64()).collect::<Vec<_>>());
        b.append_histograms(rep.as_deref(), def.as_deref());
    }
    b.set_boundary_order(*rng.pick(BoundaryOrder::VARIANTS));
    if rng.chance(5) {
        b.to_invalid();
    }
    b.valid().then(|| b.build().unwrap())
}

pub fn random_offset_index(rng: &mut Rng) -> OffsetIndex {
    let mut b = OffsetIndexBuilder::new();
    let unencoded = rng.chance(40);
    for _ in 0..rng.below(80) {
        let bytes = unencoded.then(|| rng.i64());
        b.append(rng.i64(), rng.i32(), rng.i64().abs(), bytes);
    }
    b.build()
}

pub fn random_bloom_filter(rng: &mut Rng) -> Sbbf {
    let mut filter = Sbbf::new_with_num_of_bytes(32 << rng.below(5));
    for _ in 0..rng.below(200) {
        filter.insert_hash(rng.next());
    }
    filter
}

/// The native metadata of a file and the bytes of its tail: bloom filters,
/// column indexes, offset indexes and footer, after a stand-in for the data.
pub struct File {
    /// The native metadata, with the locations of what the tail holds.
    pub metadata: ParquetMetaData,
    /// The bloom filters written, by row group and column.
    pub bloom_filters: Vec<Vec<Option<Sbbf>>>,
    pub bytes: Bytes,
}

pub fn random_file(rng: &mut Rng) -> File {
    let ref_schema = pqt::SchemaDescriptor::new(Arc::new(random_schema(rng, 6)));
    let schema: Arc<SchemaDescriptor> =
        Arc::new(schema_descriptor_from_parquet(&ref_schema).unwrap());
    let page_index = rng.chance(70);
    let num_row_groups = match rng.below(10) {
        0 => 0,
        1 => 10 + rng.below(30),
        _ => 1 + rng.below(5),
    };
    let ordinals = rng.below(5);

    let mut row_groups = Vec::new();
    let mut column_indexes = Vec::new();
    let mut offset_indexes = Vec::new();
    for rg in 0..num_row_groups {
        let columns: Vec<_> = schema
            .columns()
            .iter()
            .map(|leaf| random_chunk(rng, leaf))
            .collect();
        if page_index {
            let mut ci = Vec::new();
            let mut oi = Vec::new();
            for leaf in schema.columns() {
                ci.push(
                    rng.chance(70)
                        .then(|| {
                            random_column_index(
                                rng,
                                leaf.physical_type(),
                                leaf.type_length().unwrap_or(-1),
                            )
                        })
                        .flatten(),
                );
                oi.push(rng.chance(70).then(|| random_offset_index(rng)));
            }
            column_indexes.push(ci);
            offset_indexes.push(oi);
        }
        let sorting_columns = rng.chance(30).then(|| {
            (0..rng.below(4))
                .map(|_| SortingColumn::new(rng.i32(), rng.chance(50), rng.chance(50)))
                .collect::<Vec<_>>()
        });
        let mut row_group = RowGroupMetaData::from_columns(columns);
        row_group.set_total_byte_size(rng.i64());
        row_group.set_num_rows(rng.i64().abs());
        row_group.set_sorting_columns(sorting_columns);
        row_group.set_file_offset(rng.chance(80).then(|| rng.i64()));
        row_group.set_ordinal(match ordinals {
            0 => None,
            1 => rng.chance(50).then(|| rng.i32() as i16),
            _ => Some(rg as i16),
        });
        row_groups.push(row_group);
    }

    let key_value_metadata = match rng.below(3) {
        0 => None,
        1 => Some(Vec::new()),
        _ => Some(
            (0..1 + rng.below(4))
                .map(|i| KeyValue::new(format!("key{i}"), rng.chance(70).then(|| "v".repeat(i))))
                .collect(),
        ),
    };
    let column_orders = match rng.below(4) {
        0 => None,
        1 => Some(
            (0..schema.num_columns())
                .map(|_| match rng.below(4) {
                    0 => ColumnOrder::IEEE_754_TOTAL_ORDER,
                    1 => ColumnOrder::INT96_TIMESTAMP_ORDER,
                    _ => ColumnOrder::TYPE_DEFINED_ORDER(*rng.pick(&[
                        SortOrder::SIGNED,
                        SortOrder::UNSIGNED,
                        SortOrder::UNDEFINED,
                    ])),
                })
                .collect(),
        ),
        _ => Some(FileMetaData::column_orders_for(&schema)),
    };
    let file_metadata = FileMetaData::new(
        *rng.pick(&[1, 2]),
        row_groups.iter().map(RowGroupMetaData::num_rows).sum(),
        rng.chance(80).then(|| "par1 test".to_string()),
        key_value_metadata,
        Arc::clone(&schema),
        column_orders,
    );

    // The tail, with the locations recorded as it is written.
    let mut out = b"PAR1".to_vec();
    let padding = rng.below(100);
    out.extend(rng.bytes(padding));
    let mut bloom_filters = Vec::new();
    for rg in &mut row_groups {
        let mut filters = Vec::new();
        for col in 0..rg.num_columns() {
            let filter = rng.chance(30).then(|| random_bloom_filter(rng));
            if let Some(filter) = &filter {
                let start = out.len();
                filter.encode(&mut out);
                let mut chunk = rg.column_mut(col);
                chunk.set_bloom_filter_offset(Some(start as i64));
                chunk.set_bloom_filter_length(rng.chance(80).then_some((out.len() - start) as i32));
            }
            filters.push(filter);
        }
        bloom_filters.push(filters);
    }
    for (rg, indexes) in row_groups.iter_mut().zip(&column_indexes) {
        for (col, index) in indexes.iter().enumerate().take(rg.num_columns()) {
            if let Some(index) = index {
                let start = out.len();
                encode_column_index(&mut out, index).unwrap();
                let mut chunk = rg.column_mut(col);
                chunk.set_column_index_offset(Some(start as i64));
                chunk.set_column_index_length(Some((out.len() - start) as i32));
            }
        }
    }
    for (rg, indexes) in row_groups.iter_mut().zip(&offset_indexes) {
        for (col, index) in indexes.iter().enumerate().take(rg.num_columns()) {
            if let Some(index) = index {
                let start = out.len();
                encode_offset_index(&mut out, index).unwrap();
                let mut chunk = rg.column_mut(col);
                chunk.set_offset_index_offset(Some(start as i64));
                chunk.set_offset_index_length(Some((out.len() - start) as i32));
            }
        }
    }
    encode_footer(&mut out, &file_metadata, &row_groups, rng.chance(60)).unwrap();

    let mut metadata = ParquetMetaData::new(file_metadata, row_groups.into());
    if page_index {
        let ncols = schema.num_columns();
        metadata.set_column_indexes(
            PageIndexes::from_flat(ncols, column_indexes.into_iter().flatten().collect())
                .map(Arc::new),
        );
        metadata.set_offset_indexes(
            PageIndexes::from_flat(ncols, offset_indexes.into_iter().flatten().collect())
                .map(Arc::new),
        );
    }
    File {
        metadata,
        bloom_filters,
        bytes: Bytes::from(out),
    }
}

/// `stats` as `parquet` reads them back from a footer the native writer
/// wrote: counts that do not fit an `i64` are not written; min and max come
/// from `min_value` / `max_value` if either is written, else from the
/// deprecated `min` / `max` (and the statistics then read as deprecated);
/// NaN counts are kept for `FLOAT`, `DOUBLE` and `FIXED_LEN_BYTE_ARRAY`, the
/// exactness flags for `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` only (other
/// types read a present min or max as exact).
pub fn statistics_as_read(stats: &Statistics, t: PhysicalType) -> Statistics {
    let fit = |v: Option<u64>| v.filter(|&v| i64::try_from(v).is_ok());
    let (min, max) = (stats.min().cloned(), stats.max().cloned());
    let encoding = stats.min_max_encoding();
    let (old_min, old_max) = if encoding.writes_deprecated() {
        (min.clone(), max.clone())
    } else {
        (None, None)
    };
    let (new_min, new_max) = if encoding.writes_current() {
        (min, max)
    } else {
        (None, None)
    };
    let old_format = new_min.is_none() && new_max.is_none();
    let (min, max) = if old_format {
        (old_min, old_max)
    } else {
        (new_min, new_max)
    };
    let nan = matches!(
        t,
        PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
    )
    .then(|| fit(stats.nan_count()))
    .flatten();
    let read = Statistics::new(min, max)
        .with_distinct_count(fit(stats.distinct_count()))
        .with_null_count(fit(stats.null_count()))
        .with_min_max_encoding(if old_format {
            MinMaxEncoding::DeprecatedOnly
        } else {
            MinMaxEncoding::Current
        })
        .with_nan_count(nan);
    if matches!(
        t,
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY
    ) {
        read.with_min_is_exact(stats.min_is_exact())
            .with_max_is_exact(stats.max_is_exact())
    } else {
        read
    }
}

/// `metadata` as `parquet` reads it back from the bytes the native writer
/// wrote for it: the statistics as [`statistics_as_read`]; with no ordinals
/// written the reader numbers the row groups; a type-defined column order
/// gets the sort order of its column.
pub fn metadata_as_read(metadata: &ParquetMetaData) -> ParquetMetaData {
    let schema = metadata.file_metadata().schema_descr();
    let mut row_groups = metadata.row_groups().to_vec();
    let write_ordinals = i16::try_from(row_groups.len()).is_ok();
    for rg in &mut row_groups {
        rg.set_ordinal(rg.ordinal().filter(|_| write_ordinals));
        for (col, leaf) in schema.columns().iter().enumerate().take(rg.num_columns()) {
            let stats = rg
                .column(col)
                .statistics()
                .map(|s| statistics_as_read(s, leaf.physical_type()));
            rg.column_mut(col).set_statistics(stats);
        }
    }
    if row_groups.iter().all(|rg| rg.ordinal().is_none()) {
        for (i, rg) in row_groups.iter_mut().enumerate() {
            rg.set_ordinal(Some(i as i16));
        }
    }
    let mut file_metadata = metadata.file_metadata().clone();
    if let Some(orders) = file_metadata.column_orders() {
        let mut orders = orders.to_vec();
        for (order, leaf) in orders.iter_mut().zip(schema.columns()) {
            if let ColumnOrder::TYPE_DEFINED_ORDER(_) = *order {
                *order = ColumnOrder::TYPE_DEFINED_ORDER(ColumnOrder::sort_order_for_type(
                    leaf.logical_type(),
                    leaf.converted_type(),
                    leaf.physical_type(),
                    true,
                ));
            }
        }
        file_metadata.set_column_orders(Some(orders));
    }
    ParquetMetaData::new(file_metadata, row_groups.into())
        .with_column_indexes(metadata.column_indexes_ptr().cloned())
        .with_offset_indexes(metadata.offset_indexes_ptr().cloned())
}
