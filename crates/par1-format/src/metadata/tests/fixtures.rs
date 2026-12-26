//! Random schemas, metadata and files built both natively and with
//! `parquet`'s builders, written by both and read back by `parquet`.

use std::sync::Arc;

use parquet::basic as pq;
use parquet::data_type as pqd;
use parquet::file::metadata as pqm;
use parquet::file::metadata::page_index::PageIndexBuilder;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::index_reader::{
    decode_column_index as pq_decode_column_index, decode_offset_index as pq_decode_offset_index,
};
use parquet::file::page_index::offset_index::OffsetIndexMetaData;
use parquet::file::statistics as pqs;
use parquet::geospatial::bounding_box::BoundingBox as PqBoundingBox;
use parquet::geospatial::statistics::GeospatialStatistics as PqGeospatialStatistics;
use parquet::schema::types as pqt;

use crate::geospatial::{BoundingBox, GeospatialStatistics};
use crate::metadata::*;
use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use crate::statistics::{MinMaxEncoding, StatValue, Statistics};
use crate::test_util::{
    converted_from_parquet, logical_from_parquet, physical_from_parquet, repetition_from_parquet,
};
use crate::types::{BoundaryOrder, CompressionCodec, EncodingMask, PhysicalType};

/// SplitMix64: a small deterministic generator for the sweeps.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// True with probability `percent` / 100.
    pub(super) fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    /// An `i64` of a random magnitude, to cover every varint length; at most
    /// 2^50 in absolute value so that `parquet`'s sums do not overflow.
    pub(super) fn i64(&mut self) -> i64 {
        let bits = self.below(51) as u32;
        let v = (self.next() >> (64 - bits.max(1))) as i64;
        if self.chance(20) { -v } else { v }
    }

    fn i32(&mut self) -> i32 {
        match self.below(4) {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => self.i64() as i32,
        }
    }

    fn opt_i64(&mut self) -> Option<i64> {
        self.chance(50).then(|| self.i64())
    }

    fn opt_i32(&mut self) -> Option<i32> {
        self.chance(50).then(|| self.i32())
    }

    fn count(&mut self) -> Option<u64> {
        match self.below(5) {
            0 => None,
            1 => Some(0),
            2 => Some(u64::MAX),
            3 => Some(i64::MAX as u64 + 1),
            _ => Some(self.next() >> self.below(64)),
        }
    }

    fn f64(&mut self) -> f64 {
        match self.below(10) {
            0 => 0.0,
            1 => -0.0,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            4 => f64::NAN,
            5 => f64::from_bits(0x7ff8_0000_0000_0042),
            6 => -180.0,
            7 => 180.0,
            _ => f64::from_bits(self.next()),
        }
    }
}

fn opt_non_neg(v: i32) -> Option<i32> {
    (v >= 0).then_some(v)
}

/// Builds the native tree of a `parquet` tree through the builders.
pub(super) fn native_from_parquet(t: &pqt::Type) -> SchemaType {
    let info = t.get_basic_info();
    let logical = info.logical_type_ref().map(logical_from_parquet);
    let converted = converted_from_parquet(info.converted_type());
    let id = info.has_id().then(|| info.id());
    match t {
        pqt::Type::PrimitiveType {
            physical_type,
            type_length,
            scale,
            precision,
            ..
        } => PrimitiveType::builder(t.name(), physical_from_parquet(*physical_type))
            .with_repetition(repetition_from_parquet(info.repetition()))
            .with_logical_type(logical)
            .with_converted_type(converted)
            .with_length(opt_non_neg(*type_length))
            .with_precision(opt_non_neg(*precision))
            .with_scale(opt_non_neg(*scale))
            .with_id(id)
            .build()
            .unwrap()
            .into(),
        pqt::Type::GroupType { fields, .. } => {
            let fields = fields.iter().map(|f| native_from_parquet(f)).collect();
            let mut b = GroupType::builder(t.name())
                .with_logical_type(logical)
                .with_converted_type(converted)
                .with_fields(fields)
                .with_id(id);
            if info.has_repetition() {
                b = b.with_repetition(repetition_from_parquet(info.repetition()));
            }
            b.build().unwrap().into()
        }
    }
}

pub(super) fn native_root_from_parquet(t: &pqt::Type) -> GroupType {
    match native_from_parquet(t) {
        SchemaType::Group(g) => g,
        SchemaType::Primitive(_) => panic!("expected group root"),
    }
}

/// A schema as both crates describe it.
pub(super) struct Schemas {
    pub(super) native: Arc<SchemaDescriptor>,
    pub(super) reference: pqt::SchemaDescPtr,
}

impl Schemas {
    pub(super) fn new(root: pqt::Type) -> Self {
        let native = Arc::new(SchemaDescriptor::new(native_root_from_parquet(&root)));
        let reference = Arc::new(pqt::SchemaDescriptor::new(Arc::new(root)));
        assert_eq!(native.num_columns(), reference.num_columns());
        Self { native, reference }
    }
}

/// A leaf: physical type, logical type, converted type, length, precision
/// and scale.
type Leaf = (
    pq::Type,
    Option<pq::LogicalType>,
    pq::ConvertedType,
    i32,
    i32,
    i32,
);

fn leaf_templates() -> Vec<Leaf> {
    use pq::ConvertedType as C;
    use pq::LogicalType as L;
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
        (
            T::INT32,
            Some(L::time(true, pq::TimeUnit::MILLIS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (T::INT64, None, C::NONE, -1, -1, -1),
        (
            T::INT64,
            Some(L::timestamp(true, pq::TimeUnit::MICROS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (
            T::INT64,
            Some(L::timestamp(false, pq::TimeUnit::NANOS)),
            C::NONE,
            -1,
            -1,
            -1,
        ),
        (T::INT64, Some(L::integer(64, false)), C::NONE, -1, -1, -1),
        (T::INT64, Some(L::decimal(4, 18)), C::NONE, -1, 18, 4),
        (T::INT96, None, C::NONE, -1, -1, -1),
        (T::FLOAT, None, C::NONE, -1, -1, -1),
        (T::DOUBLE, None, C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, None, C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::String), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Json), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, Some(L::Enum), C::NONE, -1, -1, -1),
        (T::BYTE_ARRAY, None, C::UTF8, -1, -1, -1),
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
                Some("OGC:CRS84".to_string()),
                Some(pq::EdgeInterpolationAlgorithm::SPHERICAL),
            )),
            C::NONE,
            -1,
            -1,
            -1,
        ),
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
    ]
}

fn build_leaf(name: &str, leaf: &Leaf, repetition: pq::Repetition, id: Option<i32>) -> pqt::Type {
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

/// A random tree of at most depth 3 under the root, with `leaves` leaves at
/// least one.
fn random_schema(rng: &mut Rng, max_fields: usize) -> pqt::Type {
    let templates = leaf_templates();
    let mut counter = 0;
    let fields = (0..1 + rng.below(max_fields))
        .map(|_| Arc::new(random_node(rng, &templates, 0, &mut counter)))
        .collect();
    pqt::Type::group_type_builder("schema")
        .with_fields(fields)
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

    if depth >= 3 || rng.chance(60) {
        return build_leaf(&name, rng.pick(templates), repetition, id);
    }

    let fields = (0..1 + rng.below(3))
        .map(|_| Arc::new(random_node(rng, templates, depth + 1, counter)))
        .collect();
    let logical = match rng.below(6) {
        0 => Some(pq::LogicalType::List),
        1 => Some(pq::LogicalType::Map),
        _ => None,
    };
    pqt::Type::group_type_builder(&name)
        .with_repetition(repetition)
        .with_logical_type(logical)
        .with_fields(fields)
        .with_id(id)
        .build()
        .unwrap()
}

pub(super) fn pq_type(t: PhysicalType) -> pq::Type {
    *pq::Type::VARIANTS
        .iter()
        .find(|o| **o as i32 == i32::from(t))
        .unwrap()
}

fn pq_encoding(e: Encoding) -> pq::Encoding {
    *pq::Encoding::VARIANTS
        .iter()
        .find(|o| **o as i32 == i32::from(e))
        .unwrap()
}

fn pq_page_type(t: PageType) -> pq::PageType {
    *pq::PageType::VARIANTS
        .iter()
        .find(|o| **o as i32 == i32::from(t))
        .unwrap()
}

fn pq_boundary_order(b: BoundaryOrder) -> pq::BoundaryOrder {
    *pq::BoundaryOrder::VARIANTS
        .iter()
        .find(|o| **o as i32 == i32::from(b))
        .unwrap()
}

fn pq_compression(c: CompressionCodec) -> pq::Compression {
    match c {
        CompressionCodec::UNCOMPRESSED => pq::Compression::UNCOMPRESSED,
        CompressionCodec::SNAPPY => pq::Compression::SNAPPY,
        CompressionCodec::GZIP => pq::Compression::GZIP(Default::default()),
        CompressionCodec::LZO => pq::Compression::LZO,
        CompressionCodec::BROTLI => pq::Compression::BROTLI(Default::default()),
        CompressionCodec::LZ4 => pq::Compression::LZ4,
        CompressionCodec::ZSTD => pq::Compression::ZSTD(Default::default()),
        CompressionCodec::LZ4_RAW => pq::Compression::LZ4_RAW,
    }
}

/// The parameters of a [`Statistics`], to build both crates' statistics.
#[derive(Debug, Clone)]
pub(super) struct TestStats {
    pub(super) min: Option<Vec<u8>>,
    pub(super) max: Option<Vec<u8>>,
    pub(super) distinct: Option<u64>,
    pub(super) nulls: Option<u64>,
    pub(super) nans: Option<u64>,
    pub(super) deprecated: bool,
    pub(super) compatible: bool,
    pub(super) min_exact: bool,
    pub(super) max_exact: bool,
}

impl TestStats {
    fn native(&self) -> Statistics {
        let encoding = match (self.deprecated, self.compatible) {
            (true, _) => MinMaxEncoding::DeprecatedOnly,
            (false, true) => MinMaxEncoding::CurrentAndDeprecated,
            (false, false) => MinMaxEncoding::Current,
        };
        Statistics::new(
            self.min.clone().map(StatValue::from),
            self.max.clone().map(StatValue::from),
        )
        .with_distinct_count(self.distinct)
        .with_null_count(self.nulls)
        .with_min_is_exact(self.min_exact)
        .with_max_is_exact(self.max_exact)
        .with_min_max_encoding(encoding)
        .with_nan_count(self.nans)
    }

    fn reference(&self, t: PhysicalType) -> pqs::Statistics {
        macro_rules! typed {
            ($variant:ident, $conv:expr) => {{
                let conv = $conv;
                pqs::Statistics::$variant(
                    pqs::ValueStatistics::new(
                        self.min.as_deref().map(conv),
                        self.max.as_deref().map(conv),
                        self.distinct,
                        self.nulls,
                        self.deprecated,
                    )
                    .with_min_is_exact(self.min_exact)
                    .with_max_is_exact(self.max_exact)
                    .with_backwards_compatible_min_max(self.compatible)
                    .with_nan_count(self.nans),
                )
            }};
        }
        match t {
            PhysicalType::BOOLEAN => typed!(Boolean, |b: &[u8]| b[0] != 0),
            PhysicalType::INT32 => {
                typed!(Int32, |b: &[u8]| i32::from_le_bytes(b.try_into().unwrap()))
            }
            PhysicalType::INT64 => {
                typed!(Int64, |b: &[u8]| i64::from_le_bytes(b.try_into().unwrap()))
            }
            PhysicalType::INT96 => typed!(Int96, |b: &[u8]| {
                let word = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                let mut v = pqd::Int96::new();
                v.set_data(word(0), word(1), word(2));
                v
            }),
            PhysicalType::FLOAT => {
                typed!(Float, |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap()))
            }
            PhysicalType::DOUBLE => {
                typed!(Double, |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap()))
            }
            PhysicalType::BYTE_ARRAY => {
                typed!(ByteArray, |b: &[u8]| pqd::ByteArray::from(b.to_vec()))
            }
            PhysicalType::FIXED_LEN_BYTE_ARRAY => typed!(FixedLenByteArray, |b: &[u8]| {
                pqd::FixedLenByteArray::from(b.to_vec())
            }),
        }
    }
}

/// A PLAIN-encoded value of type `t`, for statistics and column indexes.
fn random_value(rng: &mut Rng, t: PhysicalType, type_length: i32) -> Vec<u8> {
    match t {
        PhysicalType::BOOLEAN => vec![u8::from(rng.chance(50))],
        PhysicalType::INT32 | PhysicalType::FLOAT => rng.bytes(4),
        PhysicalType::INT64 | PhysicalType::DOUBLE => rng.bytes(8),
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

fn random_stats(rng: &mut Rng, t: PhysicalType, type_length: i32) -> TestStats {
    let with_min_max = rng.chance(70);
    let min = (with_min_max || rng.chance(10)).then(|| random_value(rng, t, type_length));
    let max = (with_min_max || rng.chance(10)).then(|| random_value(rng, t, type_length));
    let deprecated = rng.chance(15);
    TestStats {
        min,
        max,
        distinct: rng.count(),
        nulls: rng.count(),
        nans: rng.chance(30).then(|| rng.count()).flatten(),
        deprecated,
        compatible: deprecated || rng.chance(40),
        min_exact: rng.chance(80),
        max_exact: rng.chance(80),
    }
}

const ENCODINGS: [Encoding; 10] = [
    Encoding::PLAIN,
    Encoding::PLAIN_DICTIONARY,
    Encoding::RLE,
    #[expect(deprecated, reason = "a code of the format")]
    Encoding::BIT_PACKED,
    Encoding::DELTA_BINARY_PACKED,
    Encoding::DELTA_LENGTH_BYTE_ARRAY,
    Encoding::DELTA_BYTE_ARRAY,
    Encoding::RLE_DICTIONARY,
    Encoding::BYTE_STREAM_SPLIT,
    Encoding::ALP,
];

fn codecs() -> &'static [CompressionCodec] {
    CompressionCodec::VARIANTS
}

/// A column chunk with the statistics it was built from.
pub(super) struct Chunk {
    pub(super) native: ColumnChunkMetadata,
    pub(super) stats: Option<TestStats>,
}

fn random_geospatial_stats(rng: &mut Rng) -> GeospatialStatistics {
    let bbox = rng.chance(75).then(|| {
        let mut b = BoundingBox::new(rng.f64(), rng.f64(), rng.f64(), rng.f64());
        if rng.chance(40) {
            b = b.with_z_range(rng.f64(), rng.f64());
        }
        if rng.chance(40) {
            b = b.with_m_range(rng.f64(), rng.f64());
        }
        b
    });
    let types = rng.chance(65).then(|| {
        let len = match rng.below(5) {
            0 => 16,
            _ => 1 + rng.below(5),
        };
        (0..len).map(|_| rng.i32()).collect()
    });
    GeospatialStatistics::new(bbox, types)
}

fn pq_geospatial_stats(geo: &GeospatialStatistics) -> PqGeospatialStatistics {
    let bbox = geo.bbox().map(|b| {
        let mut pb = PqBoundingBox::new(b.xmin(), b.xmax(), b.ymin(), b.ymax());
        if let Some((zmin, zmax)) = b.z_range() {
            pb = pb.with_zrange(zmin, zmax);
        }
        if let Some((mmin, mmax)) = b.m_range() {
            pb = pb.with_mrange(mmin, mmax);
        }
        pb
    });
    PqGeospatialStatistics::new(bbox, geo.geospatial_types().map(<[i32]>::to_vec))
}

pub(super) fn assert_geo_stats_parity(
    ours: Option<&GeospatialStatistics>,
    theirs: Option<&PqGeospatialStatistics>,
    label: &str,
) {
    match (ours, theirs) {
        (None, None) => {}
        (Some(o), Some(t)) => {
            assert_eq!(
                o.geospatial_types(),
                t.geospatial_types().map(Vec::as_slice),
                "{label}: geospatial_types"
            );
            match (o.bbox(), t.bounding_box()) {
                (None, None) => {}
                (Some(ob), Some(tb)) => {
                    assert_eq!(
                        ob.xmin().to_bits(),
                        tb.get_xmin().to_bits(),
                        "{label}: xmin"
                    );
                    assert_eq!(
                        ob.xmax().to_bits(),
                        tb.get_xmax().to_bits(),
                        "{label}: xmax"
                    );
                    assert_eq!(
                        ob.ymin().to_bits(),
                        tb.get_ymin().to_bits(),
                        "{label}: ymin"
                    );
                    assert_eq!(
                        ob.ymax().to_bits(),
                        tb.get_ymax().to_bits(),
                        "{label}: ymax"
                    );
                    assert_eq!(
                        ob.zmin().map(f64::to_bits),
                        tb.get_zmin().map(f64::to_bits),
                        "{label}: zmin"
                    );
                    assert_eq!(
                        ob.zmax().map(f64::to_bits),
                        tb.get_zmax().map(f64::to_bits),
                        "{label}: zmax"
                    );
                    assert_eq!(
                        ob.mmin().map(f64::to_bits),
                        tb.get_mmin().map(f64::to_bits),
                        "{label}: mmin"
                    );
                    assert_eq!(
                        ob.mmax().map(f64::to_bits),
                        tb.get_mmax().map(f64::to_bits),
                        "{label}: mmax"
                    );
                }
                (ob, tb) => panic!("{label}: bbox mismatch: {ob:?} vs {tb:?}"),
            }
        }
        (o, t) => panic!("{label}: geospatial_statistics mismatch: {o:?} vs {t:?}"),
    }
}

pub(super) fn random_chunk(rng: &mut Rng, leaf: &crate::schema::ColumnDescriptor) -> Chunk {
    let t = leaf.physical_type();
    let dictionary = rng.chance(40);
    let mut encodings = EncodingMask::default();
    for _ in 0..rng.below(5) {
        encodings.insert(*rng.pick(&ENCODINGS));
    }
    let histogram = |rng: &mut Rng| {
        rng.chance(40).then(|| {
            let len = 1 + rng.below(5);
            LevelHistogram::from((0..len).map(|_| rng.i64()).collect::<Vec<_>>())
        })
    };
    let stats = rng
        .chance(70)
        .then(|| random_stats(rng, t, leaf.type_length().unwrap_or(-1)));
    let native = ColumnChunkMetadata::new()
        .with_file_path(rng.chance(5).then(|| "other.parquet".to_string()))
        // `parquet`'s builder cannot set the deprecated file offset.
        .with_file_offset(0)
        .with_compression(*rng.pick(codecs()))
        .with_encodings(encodings)
        .with_num_values(rng.i64())
        .with_total_uncompressed_size(rng.i64())
        .with_total_compressed_size(rng.i64())
        .with_data_page_offset(rng.i64())
        .with_index_page_offset(rng.chance(10).then(|| rng.i64()))
        .with_dictionary_page_offset(dictionary.then(|| rng.i64()))
        .with_statistics(stats.as_ref().map(TestStats::native))
        .with_encoding_stats(rng.chance(70).then(|| {
            (0..rng.below(5))
                .map(|_| PageEncodingStats {
                    page_type: *rng.pick(PageType::VARIANTS),
                    encoding: *rng.pick(&ENCODINGS),
                    count: rng.i32(),
                })
                .collect()
        }))
        .with_bloom_filter_offset(rng.opt_i64())
        .with_bloom_filter_length(rng.opt_i32())
        .with_unencoded_byte_array_data_bytes(rng.chance(30).then(|| rng.i64()))
        .with_repetition_level_histogram(histogram(rng))
        .with_definition_level_histogram(histogram(rng))
        .with_geospatial_statistics(rng.chance(30).then(|| random_geospatial_stats(rng)))
        .with_offset_index_offset(rng.opt_i64())
        .with_offset_index_length(rng.opt_i32())
        .with_column_index_offset(rng.opt_i64())
        .with_column_index_length(rng.opt_i32());
    Chunk { native, stats }
}

pub(super) fn reference_chunk(
    chunk: &Chunk,
    descr: pqt::ColumnDescPtr,
) -> pqm::ColumnChunkMetaData {
    let n = &chunk.native;
    let physical = physical_from_parquet(descr.physical_type());
    let mut b = pqm::ColumnChunkMetaData::builder(descr)
        .set_compression(pq_compression(n.compression()))
        .set_encodings(n.encodings().map(pq_encoding).collect())
        .set_num_values(n.num_values())
        .set_total_uncompressed_size(n.total_uncompressed_size())
        .set_total_compressed_size(n.total_compressed_size())
        .set_data_page_offset(n.data_page_offset())
        .set_index_page_offset(n.index_page_offset())
        .set_dictionary_page_offset(n.dictionary_page_offset())
        .set_bloom_filter_offset(n.bloom_filter_offset())
        .set_bloom_filter_length(n.bloom_filter_length())
        .set_unencoded_byte_array_data_bytes(n.unencoded_byte_array_data_bytes())
        .set_repetition_level_histogram(
            n.repetition_level_histogram()
                .cloned()
                .map(|h| pqm::LevelHistogram::from(Vec::from(h))),
        )
        .set_definition_level_histogram(
            n.definition_level_histogram()
                .cloned()
                .map(|h| pqm::LevelHistogram::from(Vec::from(h))),
        )
        .set_offset_index_offset(n.offset_index_offset())
        .set_offset_index_length(n.offset_index_length())
        .set_column_index_offset(n.column_index_offset())
        .set_column_index_length(n.column_index_length());
    if let Some(path) = n.file_path() {
        b = b.set_file_path(path.to_owned());
    }
    if let Some(stats) = &chunk.stats {
        b = b.set_statistics(stats.reference(physical));
    }
    if let Some(stats) = n.encoding_stats() {
        b = b.set_page_encoding_stats(
            stats
                .iter()
                .map(|s| pqm::PageEncodingStats {
                    page_type: pq_page_type(s.page_type()),
                    encoding: pq_encoding(s.encoding()),
                    count: s.count(),
                })
                .collect(),
        );
    }
    if let Some(geo) = n.geospatial_statistics() {
        b = b.set_geo_statistics(Box::new(pq_geospatial_stats(geo)));
    }
    b.build().unwrap()
}

/// The column and offset index of one chunk, in both crates.
pub(super) struct Indexes {
    pub(super) column: Option<(ColumnIndex, ColumnIndexMetaData)>,
    pub(super) offset: Option<(OffsetIndex, OffsetIndexMetaData)>,
}

fn random_column_index(
    rng: &mut Rng,
    t: PhysicalType,
    type_length: i32,
) -> Option<(ColumnIndex, ColumnIndexMetaData)> {
    let mut native = ColumnIndexBuilder::new(t);
    let mut reference = pqm::ColumnIndexBuilder::new(pq_type(t));
    let float = matches!(
        t,
        PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
    );
    // `parquet` asserts that every page or none has a NaN count for floats.
    let nan_counts = rng.chance(60);
    let rep_len = rng.chance(40).then(|| 1 + rng.below(4));
    let def_len = rng.chance(50).then(|| 1 + rng.below(4));

    for _ in 0..rng.below(7) {
        let null_page = rng.chance(25);
        let (min, max) = if null_page && rng.chance(70) {
            (Vec::new(), Vec::new())
        } else if rng.chance(5) {
            // Longer than the type: `parquet` keeps the first bytes.
            let mut min = random_value(rng, t, type_length);
            min.extend(rng.bytes(3));
            (min, random_value(rng, t, type_length))
        } else {
            (
                random_value(rng, t, type_length),
                random_value(rng, t, type_length),
            )
        };
        let null_count = rng.i64();
        let nan_count = if float {
            nan_counts.then(|| rng.i64())
        } else {
            rng.chance(30).then(|| rng.i64())
        };
        native.append(null_page, &min, &max, Some(null_count), nan_count);
        reference.append(null_page, min, max, null_count, nan_count);

        let rep = rep_len.map(|len| (0..len).map(|_| rng.i64()).collect::<Vec<_>>());
        let def = def_len.map(|len| (0..len).map(|_| rng.i64()).collect::<Vec<_>>());
        native.append_histograms(rep.as_deref(), def.as_deref());
        reference.append_histograms(
            &rep.map(pqm::LevelHistogram::from),
            &def.map(pqm::LevelHistogram::from),
        );
    }

    let order = *rng.pick(BoundaryOrder::VARIANTS);
    native.set_boundary_order(order);
    reference.set_boundary_order(pq_boundary_order(order));
    if rng.chance(5) {
        native.to_invalid();
        reference.to_invalid();
    }
    assert_eq!(native.valid(), reference.valid());
    native
        .valid()
        .then(|| (native.build().unwrap(), reference.build().unwrap()))
}

fn random_offset_index(rng: &mut Rng) -> (OffsetIndex, OffsetIndexMetaData) {
    let mut native = OffsetIndexBuilder::new();
    let mut reference = pqm::OffsetIndexBuilder::new();
    let unencoded = rng.chance(40);
    for _ in 0..rng.below(7) {
        let (offset, size, rows) = (rng.i64(), rng.i32(), rng.i64().abs());
        let bytes = (unencoded || rng.chance(5)).then(|| rng.i64());
        native.append(offset, size, rows, bytes);
        reference.append_row_count(rows);
        reference.append_offset_and_size(offset, size);
        reference.append_unencoded_byte_array_data_bytes(bytes);
    }
    (native.build(), reference.build())
}

/// A file's metadata in both crates.
pub(super) struct File {
    pub(super) schemas: Schemas,
    pub(super) properties: FileProperties,
    pub(super) row_groups: Vec<RowGroupMetadata>,
    pub(super) chunks: Vec<Vec<Chunk>>,
    pub(super) reference_row_groups: Vec<pqm::RowGroupMetaData>,
    pub(super) indexes: Vec<Vec<Indexes>>,
    pub(super) page_index: bool,
    pub(super) write_path_in_schema: bool,
}

pub(super) fn random_file(rng: &mut Rng) -> File {
    let schemas = Schemas::new(random_schema(rng, 6));
    let page_index = rng.chance(60);
    let sorting = rng.chance(30).then(|| {
        (0..rng.below(4))
            .map(|_| SortingColumn {
                column_idx: rng.i32(),
                descending: rng.chance(50),
                nulls_first: rng.chance(50),
            })
            .collect::<Vec<_>>()
    });

    let mut row_groups = Vec::new();
    let mut chunks = Vec::new();
    let mut reference_row_groups = Vec::new();
    let mut indexes = Vec::new();
    for rg in 0..rng.below(5) {
        let mut rg_chunks: Vec<Chunk> = schemas
            .native
            .columns()
            .iter()
            .map(|leaf| random_chunk(rng, leaf))
            .collect();
        let mut rg_indexes = Vec::new();
        for (chunk, leaf) in rg_chunks.iter_mut().zip(schemas.native.columns()) {
            if page_index {
                // `parquet` sets the locations of the indexes it writes and
                // clears the others.
                let n = &mut chunk.native;
                n.set_column_index_offset(None);
                n.set_column_index_length(None);
                n.set_offset_index_offset(None);
                n.set_offset_index_length(None);
                rg_indexes.push(Indexes {
                    column: rng
                        .chance(70)
                        .then(|| {
                            random_column_index(
                                rng,
                                leaf.physical_type(),
                                leaf.type_length().unwrap_or(-1),
                            )
                        })
                        .flatten(),
                    offset: rng.chance(70).then(|| random_offset_index(rng)),
                });
            }
        }

        let ordinal = if rng.chance(90) {
            i16::try_from(rg).ok()
        } else {
            rng.opt_i32().and_then(|o| i16::try_from(o).ok())
        };
        let native = RowGroupMetadata::from_columns(rg_chunks.iter().map(|c| c.native.clone()))
            .with_total_byte_size(rng.i64())
            .with_num_rows(rng.i64().abs())
            .with_sorting_columns(sorting.clone())
            .with_file_offset(rng.chance(80).then(|| rng.i64()))
            .with_ordinal(ordinal);

        let columns = rg_chunks
            .iter()
            .zip(schemas.reference.columns())
            .map(|(c, d)| reference_chunk(c, Arc::clone(d)))
            .collect();
        let mut b = pqm::RowGroupMetaData::builder(Arc::clone(&schemas.reference))
            .set_column_metadata(columns)
            .set_total_byte_size(native.total_byte_size())
            .set_num_rows(native.num_rows())
            .set_sorting_columns(native.sorting_columns().map(|s| {
                s.iter()
                    .map(|c| pqm::SortingColumn {
                        column_idx: c.column_idx(),
                        descending: c.descending(),
                        nulls_first: c.nulls_first(),
                    })
                    .collect()
            }));
        if let Some(ordinal) = native.ordinal() {
            b = b.set_ordinal(i32::from(ordinal));
        }
        if let Some(offset) = native.file_offset() {
            b = b.set_file_offset(offset);
        }
        reference_row_groups.push(b.build().unwrap());
        row_groups.push(native);
        chunks.push(rg_chunks);
        indexes.push(rg_indexes);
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
    let properties = FileProperties::new(
        *rng.pick(&[1, 2]),
        row_groups.iter().map(RowGroupMetadata::num_rows).sum(),
        rng.chance(80).then(|| "par1 test".to_string()),
        key_value_metadata,
        Some(FileProperties::column_orders_for(&schemas.native)),
    );

    File {
        schemas,
        properties,
        row_groups,
        chunks,
        reference_row_groups,
        indexes,
        page_index,
        write_path_in_schema: rng.chance(60),
    }
}

/// What `ParquetMetaDataWriter` writes for `file`: the column indexes, the
/// offset indexes, the footer, its length and the magic.
pub(super) fn reference_bytes(file: &File) -> Vec<u8> {
    let kv = file.properties.key_value_metadata().map(|kv| {
        kv.iter()
            .map(|p| pqm::KeyValue::new(p.key().to_owned(), p.value().map(str::to_owned)))
            .collect()
    });
    let file_metadata = pqm::FileMetaData::new(
        file.properties.version(),
        file.properties.num_rows(),
        file.properties.created_by().map(str::to_owned),
        kv,
        Arc::clone(&file.schemas.reference),
        None,
    );
    let mut builder = pqm::ParquetMetaDataBuilder::new(file_metadata)
        .set_row_groups(file.reference_row_groups.clone());
    if file.page_index {
        let mut pi =
            PageIndexBuilder::try_new(file.row_groups.len(), file.schemas.reference.num_columns())
                .unwrap();
        for (rg, columns) in file.indexes.iter().enumerate() {
            for (col, indexes) in columns.iter().enumerate() {
                if let Some((_, reference)) = &indexes.column {
                    pi.try_put_column_index(reference.clone(), rg, col).unwrap();
                }
                if let Some((_, reference)) = &indexes.offset {
                    pi.try_put_offset_index(reference.clone(), rg, col).unwrap();
                }
            }
        }
        builder = builder.set_page_index(Some(Arc::new(pi.try_build().unwrap())));
    }
    let metadata = builder.build();
    let mut out = Vec::new();
    pqm::ParquetMetaDataWriter::new(&mut out, &metadata)
        .with_write_path_in_schema(file.write_path_in_schema)
        .with_preserve_page_index_locations(!file.page_index)
        .finish()
        .unwrap();
    out
}

/// The native bytes of `file` in the same layout, and its row groups with
/// the index locations set.
pub(super) fn native_bytes(file: &File) -> (Vec<u8>, Vec<RowGroupMetadata>) {
    let mut out = Vec::new();
    let mut row_groups = file.row_groups.clone();
    for (rg, columns) in file.indexes.iter().enumerate() {
        for (col, indexes) in columns.iter().enumerate() {
            if let Some((index, _)) = &indexes.column {
                let start = out.len();
                encode_column_index(&mut out, index).unwrap();
                let mut chunk = row_groups[rg].column_mut(col);
                chunk.set_column_index_offset(Some(start as i64));
                chunk.set_column_index_length(Some((out.len() - start) as i32));
            }
        }
    }

    for (rg, columns) in file.indexes.iter().enumerate() {
        for (col, indexes) in columns.iter().enumerate() {
            if let Some((index, _)) = &indexes.offset {
                let start = out.len();
                encode_offset_index(&mut out, index).unwrap();
                let mut chunk = row_groups[rg].column_mut(col);
                chunk.set_offset_index_offset(Some(start as i64));
                chunk.set_offset_index_length(Some((out.len() - start) as i32));
            }
        }
    }

    encode_footer(
        &mut out,
        &file.properties,
        &file.schemas.native,
        &row_groups,
        file.write_path_in_schema,
    )
    .unwrap();

    (out, row_groups)
}

pub(super) fn assert_same_bytes(native: &[u8], reference: &[u8], what: &str) {
    if native != reference {
        let at = native
            .iter()
            .zip(reference)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| native.len().min(reference.len()));

        let window = |b: &[u8]| b[at.saturating_sub(8)..(at + 8).min(b.len())].to_vec();
        panic!(
            "{what}: {} native bytes, {} reference bytes, first difference at {at}: {:?} vs {:?}",
            native.len(),
            reference.len(),
            window(native),
            window(reference)
        );
    }
}

/// The `FileMetaData` bytes of a buffer that ends with a footer.
pub(super) fn footer_of(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    assert_eq!(&bytes[len - 4..], PARQUET_MAGIC);
    let footer_len = u32::from_le_bytes(bytes[len - 8..len - 4].try_into().unwrap()) as usize;
    &bytes[len - 8 - footer_len..len - 8]
}

fn pq_histogram(h: Option<&pqm::LevelHistogram>) -> Option<&[i64]> {
    h.map(pqm::LevelHistogram::values)
}

/// The min and max of page `i` of a decoded column index, as bytes.
pub(super) fn decoded_min_max(
    index: &ColumnIndexMetaData,
    i: usize,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    use parquet::data_type::AsBytes;
    macro_rules! values {
        ($index:expr) => {
            (
                $index.min_value(i).map(|v| v.as_bytes().to_vec()),
                $index.max_value(i).map(|v| v.as_bytes().to_vec()),
            )
        };
    }
    match index {
        ColumnIndexMetaData::BOOLEAN(x) => values!(x),
        ColumnIndexMetaData::INT32(x) => values!(x),
        ColumnIndexMetaData::INT64(x) => values!(x),
        ColumnIndexMetaData::INT96(x) => values!(x),
        ColumnIndexMetaData::FLOAT(x) => values!(x),
        ColumnIndexMetaData::DOUBLE(x) => values!(x),
        ColumnIndexMetaData::BYTE_ARRAY(x) | ColumnIndexMetaData::FIXED_LEN_BYTE_ARRAY(x) => (
            x.min_value(i).map(<[u8]>::to_vec),
            x.max_value(i).map(<[u8]>::to_vec),
        ),
    }
}

pub(super) fn check_column_index(native: &ColumnIndex, bytes: &[u8], t: PhysicalType) {
    compare_column_index(native, &pq_decode_column_index(bytes, pq_type(t)).unwrap());
}

/// Checks a column index against what `parquet` decoded of it.
pub(super) fn compare_column_index(native: &ColumnIndex, decoded: &ColumnIndexMetaData) {
    assert_eq!(decoded.num_pages() as usize, native.num_pages());
    assert_eq!(
        decoded.get_boundary_order().map(|o| o as i32),
        Some(i32::from(native.boundary_order()))
    );
    assert_eq!(
        decoded.null_counts().map(Vec::as_slice),
        native.null_counts()
    );
    assert_eq!(decoded.nan_counts().map(Vec::as_slice), native.nan_counts());
    for page in 0..native.num_pages() {
        assert_eq!(decoded.is_null_page(page), native.is_null_page(page));
        assert_eq!(
            decoded.repetition_level_histogram(page),
            native.repetition_level_histogram(page)
        );
        assert_eq!(
            decoded.definition_level_histogram(page),
            native.definition_level_histogram(page)
        );
        let (min, max) = decoded_min_max(decoded, page);
        assert_eq!(min.as_deref(), native.min_value(page));
        assert_eq!(max.as_deref(), native.max_value(page));
    }
}

fn check_offset_index(native: &OffsetIndex, bytes: &[u8]) {
    compare_offset_index(native, &pq_decode_offset_index(bytes).unwrap());
}

/// Checks an offset index against what `parquet` decoded of it.
pub(super) fn compare_offset_index(native: &OffsetIndex, decoded: &OffsetIndexMetaData) {
    let locations: Vec<_> = decoded
        .page_locations()
        .iter()
        .map(|l| PageLocation::new(l.offset, l.compressed_page_size, l.first_row_index))
        .collect();
    assert_eq!(locations, native.page_locations());
    assert_eq!(
        decoded.unencoded_byte_array_data_bytes().map(Vec::as_slice),
        native.unencoded_byte_array_data_bytes()
    );
}

/// Checks what `parquet` reads of the statistics: it keeps NaN counts and
/// exactness only for some types, and min and max of the deprecated fields
/// only for some sort orders.
fn check_statistics(spec: &TestStats, decoded: Option<&pqs::Statistics>, t: PhysicalType) {
    let decoded = decoded.expect("statistics were written");
    let fits = |v: Option<u64>| v.filter(|&v| i64::try_from(v).is_ok());
    assert_eq!(decoded.null_count_opt(), fits(spec.nulls));
    assert_eq!(decoded.distinct_count_opt(), fits(spec.distinct));
    let float = matches!(
        t,
        PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
    );
    if float {
        assert_eq!(decoded.nan_count_opt(), fits(spec.nans));
    }
    if !spec.deprecated {
        assert_eq!(decoded.min_bytes_opt(), spec.min.as_deref());
        assert_eq!(decoded.max_bytes_opt(), spec.max.as_deref());
    }
    let exactness = matches!(
        t,
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY
    );
    if !spec.deprecated && exactness {
        assert_eq!(decoded.min_is_exact(), spec.min.is_some() && spec.min_exact);
        assert_eq!(decoded.max_is_exact(), spec.max.is_some() && spec.max_exact);
    }
}

fn check_chunk(chunk: &Chunk, n: ColumnChunkRef<'_>, d: &pqm::ColumnChunkMetaData) {
    compare_chunk_fields(n, d);
    let t = physical_from_parquet(d.column_type());
    match &chunk.stats {
        Some(spec) => check_statistics(spec, d.statistics(), t),
        None => assert!(d.statistics().is_none()),
    }
}

/// Checks the fields of a column chunk but its statistics against what
/// `parquet` decoded of it.
pub(super) fn compare_chunk_fields(n: ColumnChunkRef<'_>, d: &pqm::ColumnChunkMetaData) {
    assert_eq!(d.file_path(), n.file_path());
    assert_eq!(d.file_offset(), n.file_offset());
    assert_eq!(d.compression_codec() as i32, i32::from(n.compression()));
    assert_eq!(d.encodings_mask().as_i32(), n.encodings_mask().as_i32());
    assert_eq!(d.num_values(), n.num_values());
    assert_eq!(d.uncompressed_size(), n.total_uncompressed_size());
    assert_eq!(d.compressed_size(), n.total_compressed_size());
    assert_eq!(d.data_page_offset(), n.data_page_offset());
    assert_eq!(d.index_page_offset(), n.index_page_offset());
    assert_eq!(d.dictionary_page_offset(), n.dictionary_page_offset());
    assert_eq!(d.bloom_filter_offset(), n.bloom_filter_offset());
    assert_eq!(d.bloom_filter_length(), n.bloom_filter_length());
    assert_eq!(d.offset_index_offset(), n.offset_index_offset());
    assert_eq!(d.offset_index_length(), n.offset_index_length());
    assert_eq!(d.column_index_offset(), n.column_index_offset());
    assert_eq!(d.column_index_length(), n.column_index_length());
    assert_eq!(
        d.unencoded_byte_array_data_bytes(),
        n.unencoded_byte_array_data_bytes()
    );
    assert_eq!(
        pq_histogram(d.repetition_level_histogram()),
        n.repetition_level_histogram()
    );
    assert_eq!(
        pq_histogram(d.definition_level_histogram()),
        n.definition_level_histogram()
    );
    let stats = d.page_encoding_stats().map(|stats| {
        stats
            .iter()
            .map(|s| (s.page_type as i32, s.encoding as i32, s.count))
            .collect::<Vec<_>>()
    });
    let expected = n.encoding_stats().map(|stats| {
        stats
            .iter()
            .map(|s| (i32::from(s.page_type), i32::from(s.encoding), s.count))
            .collect::<Vec<_>>()
    });
    assert_eq!(stats, expected);
    assert_geo_stats_parity(n.geospatial_statistics(), d.geo_statistics(), "chunk");
}

/// Decodes `bytes`, the native output for `file`, with `parquet` and checks
/// that the fields survive.
pub(super) fn check_read_back(file: &File, bytes: &[u8], row_groups: &[RowGroupMetadata]) {
    let options = pqm::ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);
    let decoded =
        pqm::ParquetMetaDataReader::decode_metadata_with_options(footer_of(bytes), Some(&options))
            .unwrap();
    let fm = decoded.file_metadata();
    assert_eq!(fm.version(), file.properties.version());
    assert_eq!(fm.num_rows(), file.properties.num_rows());
    assert_eq!(fm.created_by(), file.properties.created_by());
    assert_eq!(
        fm.key_value_metadata().map(|kv| kv
            .iter()
            .map(|p| (p.key.as_str(), p.value.as_deref()))
            .collect::<Vec<_>>()),
        file.properties
            .key_value_metadata()
            .map(|kv| kv.iter().map(|p| (p.key(), p.value())).collect())
    );
    assert_eq!(fm.schema(), file.schemas.reference.root_schema());
    assert_eq!(
        fm.column_orders().map(|o| format!("{o:?}")),
        file.properties.column_orders().map(|o| format!("{o:?}"))
    );
    assert_eq!(decoded.num_row_groups(), row_groups.len());
    let ordinals = i16::try_from(row_groups.len()).is_ok();

    for (rg_idx, (rg, d)) in row_groups.iter().zip(decoded.row_groups()).enumerate() {
        assert_eq!(d.num_rows(), rg.num_rows());
        assert_eq!(d.total_byte_size(), rg.total_byte_size());
        assert_eq!(d.compressed_size(), rg.compressed_size());
        assert_eq!(d.file_offset(), rg.file_offset());
        if ordinals && let Some(o) = rg.ordinal() {
            assert_eq!(d.ordinal(), Some(i32::from(o)));
        }
        assert_eq!(
            d.sorting_columns().map(|s| s
                .iter()
                .map(|c| (c.column_idx, c.descending, c.nulls_first))
                .collect::<Vec<_>>()),
            rg.sorting_columns().map(|s| s
                .iter()
                .map(|c| (c.column_idx(), c.descending(), c.nulls_first()))
                .collect())
        );
        for (col, (n, dc)) in rg.chunks().zip(d.columns()).enumerate() {
            let chunk = &file.chunks[rg_idx][col];
            check_chunk(chunk, n, dc);
            let leaf = file.schemas.native.column(col);
            assert_eq!(dc.column_path().parts(), leaf.path().parts());
            assert_eq!(dc.column_type() as i32, i32::from(leaf.physical_type()));

            let Some(indexes) = file.indexes.get(rg_idx).and_then(|r| r.get(col)) else {
                continue;
            };
            let slice = |offset: Option<i64>, length: Option<i32>| {
                let start = offset.unwrap() as usize;
                &bytes[start..start + length.unwrap() as usize]
            };
            if let Some((index, _)) = &indexes.column {
                let b = slice(n.column_index_offset(), n.column_index_length());
                check_column_index(index, b, leaf.physical_type());
            }
            if let Some((index, _)) = &indexes.offset {
                check_offset_index(
                    index,
                    slice(n.offset_index_offset(), n.offset_index_length()),
                );
            }
        }
    }
}
