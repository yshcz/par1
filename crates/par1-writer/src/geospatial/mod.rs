//! Geospatial statistics accumulators for Parquet `GEOMETRY` and `GEOGRAPHY`
//! columns.
//!
//! By default, the writer computes [`GeospatialStatistics`] for
//! [`LogicalType::Geometry`](par1_format::types::LogicalType::Geometry) columns
//! using [`WkbGeometryBounder`] directly without dynamic dispatch, and omits
//! geospatial statistics for
//! [`LogicalType::Geography`](par1_format::types::LogicalType::Geography)
//! columns (whose geodesic bounding boxes depend on spherical or ellipsoidal
//! edge interpolation).
//!
//! Pass a custom accumulator builder to
//! [`WriteOptions::with_geo_stats`](crate::WriteOptions::with_geo_stats) to
//! supply geodesic bounding-box computation for `GEOGRAPHY` columns or
//! customize `GEOMETRY` bounding.

mod crs;
mod schema;
mod stats;

pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
pub use par1_ir::geospatial::WkbGeometryBounder;

pub(crate) use crs::CrsMetadata;
pub(crate) use schema::{
    GeospatialColumn, GeospatialSchema, GeospatialState, accepts_observed_geospatial,
    validate_geospatial_storage,
};
pub(crate) use stats::GeoStats;
pub use stats::GeoStatsAccumulator;
