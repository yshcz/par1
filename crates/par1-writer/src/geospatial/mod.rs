//! Geospatial schema validation, CRS metadata resolution, and statistics types
//! for Parquet `GEOMETRY` and `GEOGRAPHY` columns.

mod crs;
mod schema;

pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
pub use par1_ir::geospatial::WkbGeometryBounder;

pub(crate) use crs::CrsMetadata;
pub(crate) use schema::{
    GeospatialColumn, GeospatialSchema, GeospatialState, accepts_observed_geospatial,
    validate_geospatial_storage,
};
