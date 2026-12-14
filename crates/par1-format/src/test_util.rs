//! Conversions from the types of the `parquet` crate, for the tests that
//! compare against it.
//!
//! `par1-compat` has the same conversions, but it depends on this crate, so
//! the tests here cannot use it.

use parquet::basic as pq;
use parquet::column::page::{CompressedPage, Page, PageWriter};
use parquet::file::writer::{SerializedPageWriter, TrackedWrite};

use crate::types::{
    ConvertedType, EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition, TimeUnit,
};

/// Converts a `parquet` logical type into the native one.
pub(crate) fn logical_from_parquet(t: &pq::LogicalType) -> LogicalType {
    let unit = |u: &pq::TimeUnit| match u {
        pq::TimeUnit::MILLIS => TimeUnit::MILLIS,
        pq::TimeUnit::MICROS => TimeUnit::MICROS,
        pq::TimeUnit::NANOS => TimeUnit::NANOS,
    };
    match t {
        pq::LogicalType::String => LogicalType::String,
        pq::LogicalType::Map => LogicalType::Map,
        pq::LogicalType::List => LogicalType::List,
        pq::LogicalType::Enum => LogicalType::Enum,
        pq::LogicalType::Decimal(d) => LogicalType::decimal(d.scale, d.precision),
        pq::LogicalType::Date => LogicalType::Date,
        pq::LogicalType::Time(t) => LogicalType::time(t.is_adjusted_to_u_t_c, unit(&t.unit)),
        pq::LogicalType::Timestamp(t) => {
            LogicalType::timestamp(t.is_adjusted_to_u_t_c, unit(&t.unit))
        }
        pq::LogicalType::Integer(i) => LogicalType::integer(i.bit_width, i.is_signed),
        pq::LogicalType::Unknown => LogicalType::Unknown,
        pq::LogicalType::Json => LogicalType::Json,
        pq::LogicalType::Bson => LogicalType::Bson,
        pq::LogicalType::Uuid => LogicalType::Uuid,
        pq::LogicalType::Float16 => LogicalType::Float16,
        pq::LogicalType::Variant(v) => LogicalType::variant(v.specification_version),
        pq::LogicalType::Geometry(g) => LogicalType::geometry(g.crs.clone()),
        pq::LogicalType::Geography(g) => LogicalType::geography(
            g.crs.clone(),
            g.algorithm.map(|a| match a {
                pq::EdgeInterpolationAlgorithm::SPHERICAL => EdgeInterpolationAlgorithm::SPHERICAL,
                pq::EdgeInterpolationAlgorithm::VINCENTY => EdgeInterpolationAlgorithm::VINCENTY,
                pq::EdgeInterpolationAlgorithm::THOMAS => EdgeInterpolationAlgorithm::THOMAS,
                pq::EdgeInterpolationAlgorithm::ANDOYER => EdgeInterpolationAlgorithm::ANDOYER,
                pq::EdgeInterpolationAlgorithm::KARNEY => EdgeInterpolationAlgorithm::KARNEY,
                pq::EdgeInterpolationAlgorithm::_Unknown(c) => {
                    EdgeInterpolationAlgorithm::_Unknown(c)
                }
            }),
        ),
        pq::LogicalType::File => LogicalType::File,
        pq::LogicalType::_Unknown { field_id } => LogicalType::_Unknown {
            field_id: *field_id,
        },
    }
}

pub(crate) fn physical_from_parquet(t: pq::Type) -> PhysicalType {
    PhysicalType::try_from(t as i32).unwrap()
}

pub(crate) fn converted_from_parquet(t: pq::ConvertedType) -> Option<ConvertedType> {
    match t {
        pq::ConvertedType::NONE => None,
        other => Some(ConvertedType::from(other as i32)),
    }
}

pub(crate) fn repetition_from_parquet(t: pq::Repetition) -> Repetition {
    Repetition::try_from(t as i32).unwrap()
}

/// Every logical type the reference implementation can construct, each with a valid
/// integer bit width (`parquet` panics on others).
pub(crate) fn parquet_logical_types() -> Vec<pq::LogicalType> {
    let mut v = vec![
        pq::LogicalType::String,
        pq::LogicalType::Map,
        pq::LogicalType::List,
        pq::LogicalType::Enum,
        pq::LogicalType::decimal(0, 1),
        pq::LogicalType::decimal(2, 9),
        pq::LogicalType::decimal(4, 18),
        pq::LogicalType::decimal(10, 38),
        pq::LogicalType::Date,
        pq::LogicalType::Unknown,
        pq::LogicalType::Json,
        pq::LogicalType::Bson,
        pq::LogicalType::Uuid,
        pq::LogicalType::Float16,
        pq::LogicalType::variant(None),
        pq::LogicalType::variant(Some(1)),
        pq::LogicalType::geometry(None),
        pq::LogicalType::geometry(Some("srid:4326".to_string())),
        pq::LogicalType::geography(None, None),
        pq::LogicalType::geography(None, Some(pq::EdgeInterpolationAlgorithm::KARNEY)),
        pq::LogicalType::File,
        pq::LogicalType::_Unknown { field_id: 99 },
    ];
    for unit in [
        pq::TimeUnit::MILLIS,
        pq::TimeUnit::MICROS,
        pq::TimeUnit::NANOS,
    ] {
        for utc in [false, true] {
            v.push(pq::LogicalType::time(utc, unit));
            v.push(pq::LogicalType::timestamp(utc, unit));
        }
    }
    for width in [8, 16, 32, 64] {
        for signed in [false, true] {
            v.push(pq::LogicalType::integer(width, signed));
        }
    }
    v
}

/// Keeps the first bytes written to it, so pages with huge bodies can be
/// written without copying the body.
struct Prefix {
    keep: usize,
    bytes: Vec<u8>,
}

impl std::io::Write for Prefix {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let take = buf.len().min(self.keep - self.bytes.len());
        self.bytes.extend_from_slice(&buf[..take]);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The header bytes `SerializedPageWriter` writes for `page`.
pub(crate) fn reference_header(
    page: Page,
    uncompressed_size: usize,
) -> parquet::errors::Result<Vec<u8>> {
    let body = page.buffer().len();
    let mut sink = TrackedWrite::new(Prefix {
        keep: 4096,
        bytes: Vec::new(),
    });

    let spec = SerializedPageWriter::new(&mut sink)
        .write_page(CompressedPage::new(page, uncompressed_size))?;
    let header_len = spec.bytes_written as usize - body;
    assert_eq!(spec.compressed_size, body + header_len);
    assert_eq!(spec.uncompressed_size, uncompressed_size + header_len);
    let mut bytes = sink.into_inner()?.bytes;
    bytes.truncate(header_len);

    Ok(bytes)
}
