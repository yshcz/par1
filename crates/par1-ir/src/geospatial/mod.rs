//! Geospatial logical type representations, canonical CRS comparison, ISO WKB
//! bounding, and bounding-box intersection math shared across `par1-ir`,
//! `par1-writer`, `par1-reader`, `par1-arrow`, and `par1-row`.
//!
//! # Components
//!
//! - [`GeospatialKind`], [`GeospatialType`], [`GeospatialRef`],
//!   [`ResolvedGeospatialType`], [`CanonicalCrs`]: planar `GEOMETRY` and
//!   geodesic `GEOGRAPHY` logical type metadata carried on [`crate::IrType`],
//!   plus their CRS- and algorithm-resolved form.
//! - [`WkbGeometryBounder`]: pure-Rust, zero-dependency ISO WKB parser and
//!   column-chunk [`GeospatialStatistics`] accumulator supporting all 28 ISO
//!   geometry type codes (`XY`, `XYZ`, `XYM`, `XYZM`), mixed parent/child
//!   endianness, per-scalar `NaN` skipping, and safe `±Inf` / depth / overflow
//!   handling.
//! - Bounding-box pruning helpers ([`validate_query_bbox`],
//!   [`geometry_bbox_may_intersect`], [`geography_bbox_may_intersect`],
//!   [`is_point_only_geospatial_types`]) and row-level WKB evaluation
//!   ([`wkb_matches_bbox`]).

mod bbox;
#[doc(hidden)]
pub mod crs;
#[doc(hidden)]
pub mod json;
mod wkb;

use std::fmt;

pub use bbox::{
    geography_bbox_may_intersect, geometry_bbox_may_intersect, is_point_only_geospatial_types,
    validate_query_bbox, wkb_matches_bbox,
};
pub use crs::CanonicalCrs;
pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
use par1_format::metadata::KeyValue;
use par1_format::types::LogicalType;
pub use par1_format::types::{EdgeInterpolationAlgorithm, GeographyType, GeometryType};
pub use wkb::{MAX_WKB_DEPTH, WkbGeometryBounder};

/// Distinguishes planar `GEOMETRY` from geodesic `GEOGRAPHY` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeospatialKind {
    /// Planar `GEOMETRY` (linear edge interpolation).
    Geometry,
    /// Non-planar `GEOGRAPHY` (geodesic edge interpolation on a sphere or ellipsoid).
    Geography,
}

impl GeospatialKind {
    /// Returns whether a column chunk's `stats` [`BoundingBox`] may intersect
    /// `query` under this geospatial kind's coordinate rules.
    #[inline]
    #[must_use]
    pub fn bbox_may_intersect(self, stats: &BoundingBox, query: &BoundingBox) -> bool {
        match self {
            Self::Geometry => geometry_bbox_may_intersect(stats, query),
            Self::Geography => geography_bbox_may_intersect(stats, query),
        }
    }

    /// Evaluates whether a single non-null ISO WKB value matches `query` under
    /// this geospatial kind's semantics.
    #[inline]
    #[must_use]
    pub fn wkb_matches_bbox(self, wkb: &[u8], query: &BoundingBox) -> bool {
        wkb_matches_bbox(wkb, query, self)
    }
}

/// Borrowed view of a geospatial logical type (`GEOMETRY` or `GEOGRAPHY`).
///
/// Returned by [`crate::IrType::geospatial_ref`] so callers can inspect CRS,
/// algorithm, and planar vs. geodesic semantics without cloning CRS strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeospatialRef<'a> {
    /// Planar `GEOMETRY` (linear edge interpolation).
    Geometry(&'a GeometryType),
    /// Non-planar `GEOGRAPHY` (geodesic edge interpolation on a sphere or ellipsoid).
    Geography(&'a GeographyType),
}

impl<'a> GeospatialRef<'a> {
    /// Returns the planar vs. geodesic [`GeospatialKind`].
    #[inline]
    #[must_use]
    pub const fn kind(self) -> GeospatialKind {
        match self {
            Self::Geometry(_) => GeospatialKind::Geometry,
            Self::Geography(_) => GeospatialKind::Geography,
        }
    }

    /// Returns the explicit CRS string, or `None` when the Parquet default
    /// (`OGC:CRS84`) applies.
    #[inline]
    #[must_use]
    pub fn crs(self) -> Option<&'a str> {
        match self {
            Self::Geometry(g) => g.crs.as_deref(),
            Self::Geography(g) => g.crs.as_deref(),
        }
    }

    /// Returns the explicit edge interpolation algorithm for `GEOGRAPHY`, or
    /// `None` for `GEOMETRY` or when unset (defaulting to spherical).
    #[inline]
    #[must_use]
    pub const fn algorithm(self) -> Option<EdgeInterpolationAlgorithm> {
        match self {
            Self::Geometry(_) => None,
            Self::Geography(g) => g.algorithm,
        }
    }

    /// Returns whether this type is planar `GEOMETRY`.
    #[inline]
    #[must_use]
    pub const fn is_geometry(self) -> bool {
        matches!(self, Self::Geometry(_))
    }

    /// Returns whether this type is non-planar `GEOGRAPHY`.
    #[inline]
    #[must_use]
    pub const fn is_geography(self) -> bool {
        matches!(self, Self::Geography(_))
    }

    /// Resolves CRS (expanding any `"projjson:<key>"` reference against
    /// `key_value_metadata`) and defaults omitted `GEOGRAPHY` edge
    /// interpolation to [`EdgeInterpolationAlgorithm::SPHERICAL`].
    #[must_use]
    pub fn resolve(self, key_value_metadata: Option<&[KeyValue]>) -> ResolvedGeospatialType {
        self.resolve_with_lookup(|key| crs::lookup_kv(key_value_metadata, key))
    }

    /// Resolves CRS using a custom metadata lookup closure for `"projjson:<key>"`
    /// references and defaults omitted `GEOGRAPHY` edge interpolation to
    /// [`EdgeInterpolationAlgorithm::SPHERICAL`].
    #[must_use]
    pub fn resolve_with_lookup<'b>(
        self,
        lookup: impl Fn(&str) -> Option<&'b str>,
    ) -> ResolvedGeospatialType {
        match self {
            Self::Geometry(g) => ResolvedGeospatialType::Geometry {
                crs: crs::canonicalize_parquet_crs_with_lookup(g.crs.as_deref(), lookup),
            },
            Self::Geography(g) => ResolvedGeospatialType::Geography {
                crs: crs::canonicalize_parquet_crs_with_lookup(g.crs.as_deref(), lookup),
                algorithm: g.algorithm.unwrap_or(EdgeInterpolationAlgorithm::SPHERICAL),
            },
        }
    }

    /// Clones into an owned [`GeospatialType`].
    #[must_use]
    pub fn to_owned(self) -> GeospatialType {
        match self {
            Self::Geometry(g) => GeospatialType::Geometry(g.clone()),
            Self::Geography(g) => GeospatialType::Geography(g.clone()),
        }
    }

    /// Converts into the corresponding Parquet [`LogicalType`].
    #[must_use]
    pub fn to_logical_type(self) -> LogicalType {
        match self {
            Self::Geometry(g) => LogicalType::Geometry(g.clone()),
            Self::Geography(g) => LogicalType::Geography(g.clone()),
        }
    }

    /// Borrows a [`GeospatialRef`] from a Parquet [`LogicalType`], if it is
    /// [`LogicalType::Geometry`] or [`LogicalType::Geography`].
    #[inline]
    #[must_use]
    pub const fn from_logical_type(logical_type: &'a LogicalType) -> Option<Self> {
        match logical_type {
            LogicalType::Geometry(g) => Some(Self::Geometry(g)),
            LogicalType::Geography(g) => Some(Self::Geography(g)),
            _ => None,
        }
    }
}

impl fmt::Display for GeospatialRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(g) => match &g.crs {
                Some(crs) => write!(f, "Geometry({crs})"),
                None => f.write_str("Geometry"),
            },
            Self::Geography(g) => match (&g.crs, g.algorithm) {
                (Some(crs), Some(alg)) => write!(f, "Geography({crs}, {alg:?})"),
                (Some(crs), None) => write!(f, "Geography({crs})"),
                (None, Some(alg)) => write!(f, "Geography({alg:?})"),
                (None, None) => f.write_str("Geography"),
            },
        }
    }
}

/// Owned geospatial logical type metadata (`GEOMETRY` or `GEOGRAPHY`).
///
/// Mirrors Parquet's [`LogicalType::Geometry`] and [`LogicalType::Geography`]
/// annotations independently of [`crate::BinaryLayout`]. Use
/// [`crate::IrType::geometry`], [`crate::IrType::geography`], or
/// [`crate::IrType::with_geospatial`] to construct geospatial IR types.
///
/// CRS strings are passed through as opaque metadata without a bundled CRS
/// registry (such as PROJ); callers constructing [`Self::Geography`] are
/// responsible for supplying a geographic CRS (`[-180, 180] × [-90, 90]`) per
/// the Parquet specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GeospatialType {
    /// Planar `GEOMETRY` (linear edge interpolation).
    Geometry(GeometryType),
    /// Non-planar `GEOGRAPHY` (geodesic edge interpolation on a sphere or ellipsoid).
    Geography(GeographyType),
}

impl GeospatialType {
    /// Constructs a [`Self::Geometry`] annotation with optional CRS string
    /// (`OGC:CRS84` when `None`).
    #[inline]
    #[must_use]
    pub const fn geometry(crs: Option<String>) -> Self {
        Self::Geometry(GeometryType { crs })
    }

    /// Constructs a [`Self::Geography`] annotation with optional CRS string
    /// (`OGC:CRS84` when `None`) and edge interpolation algorithm
    /// ([`EdgeInterpolationAlgorithm::SPHERICAL`] when `None`).
    #[inline]
    #[must_use]
    pub const fn geography(
        crs: Option<String>,
        algorithm: Option<EdgeInterpolationAlgorithm>,
    ) -> Self {
        Self::Geography(GeographyType { crs, algorithm })
    }

    /// Returns the planar vs. geodesic [`GeospatialKind`] of this annotation.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> GeospatialKind {
        match self {
            Self::Geometry(_) => GeospatialKind::Geometry,
            Self::Geography(_) => GeospatialKind::Geography,
        }
    }

    /// Returns the explicit CRS string, or `None` when the Parquet default
    /// (`OGC:CRS84`) applies.
    #[inline]
    #[must_use]
    pub fn crs(&self) -> Option<&str> {
        match self {
            Self::Geometry(g) => g.crs.as_deref(),
            Self::Geography(g) => g.crs.as_deref(),
        }
    }

    /// Returns the explicit edge interpolation algorithm for `GEOGRAPHY`, or
    /// `None` for `GEOMETRY` or when unset (defaulting to spherical).
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Option<EdgeInterpolationAlgorithm> {
        match self {
            Self::Geometry(_) => None,
            Self::Geography(g) => g.algorithm,
        }
    }

    /// Returns whether this annotation is planar `GEOMETRY`.
    #[inline]
    #[must_use]
    pub const fn is_geometry(&self) -> bool {
        matches!(self, Self::Geometry(_))
    }

    /// Returns whether this annotation is non-planar `GEOGRAPHY`.
    #[inline]
    #[must_use]
    pub const fn is_geography(&self) -> bool {
        matches!(self, Self::Geography(_))
    }

    /// Borrows this value as a [`GeospatialRef`].
    #[inline]
    #[must_use]
    pub const fn as_ref(&self) -> GeospatialRef<'_> {
        match self {
            Self::Geometry(g) => GeospatialRef::Geometry(g),
            Self::Geography(g) => GeospatialRef::Geography(g),
        }
    }

    /// Resolves this annotation's CRS (expanding any `"projjson:<key>"`
    /// reference against `key_value_metadata`) and defaults omitted `GEOGRAPHY`
    /// edge interpolation to [`EdgeInterpolationAlgorithm::SPHERICAL`].
    #[must_use]
    pub fn resolve(&self, key_value_metadata: Option<&[KeyValue]>) -> ResolvedGeospatialType {
        self.as_ref().resolve(key_value_metadata)
    }

    /// Converts this annotation into the corresponding Parquet [`LogicalType`].
    #[must_use]
    pub fn to_logical_type(&self) -> LogicalType {
        self.as_ref().to_logical_type()
    }

    /// Extracts a geospatial annotation from a Parquet [`LogicalType`], if it
    /// is [`LogicalType::Geometry`] or [`LogicalType::Geography`].
    #[must_use]
    pub fn from_logical_type(logical_type: &LogicalType) -> Option<Self> {
        GeospatialRef::from_logical_type(logical_type).map(GeospatialRef::to_owned)
    }
}

/// Resolved geospatial type after expanding any `"projjson:<key>"` CRS
/// reference against file key-value metadata and normalizing omitted
/// `GEOGRAPHY` edge interpolation to [`EdgeInterpolationAlgorithm::SPHERICAL`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedGeospatialType {
    /// Planar `GEOMETRY` with canonicalized CRS.
    Geometry {
        /// Canonicalized CRS.
        crs: CanonicalCrs,
    },
    /// Geodesic `GEOGRAPHY` with canonicalized CRS and normalized edge
    /// interpolation algorithm.
    Geography {
        /// Canonicalized CRS.
        crs: CanonicalCrs,
        /// Normalized edge interpolation algorithm (`None` defaults to
        /// `SPHERICAL`).
        algorithm: EdgeInterpolationAlgorithm,
    },
}

impl ResolvedGeospatialType {
    /// Returns the planar vs. geodesic [`GeospatialKind`].
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> GeospatialKind {
        match self {
            Self::Geometry { .. } => GeospatialKind::Geometry,
            Self::Geography { .. } => GeospatialKind::Geography,
        }
    }

    /// Returns the canonicalized CRS.
    #[inline]
    #[must_use]
    pub const fn crs(&self) -> &CanonicalCrs {
        match self {
            Self::Geometry { crs } | Self::Geography { crs, .. } => crs,
        }
    }

    /// Returns the normalized edge interpolation algorithm for `GEOGRAPHY`, or
    /// `None` for `GEOMETRY`.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Option<EdgeInterpolationAlgorithm> {
        match self {
            Self::Geometry { .. } => None,
            Self::Geography { algorithm, .. } => Some(*algorithm),
        }
    }

    /// Returns `true` unless this is a `GEOGRAPHY` with an unknown edge
    /// interpolation algorithm.
    #[inline]
    #[must_use]
    pub const fn has_known_algorithm(&self) -> bool {
        !matches!(
            self,
            Self::Geography {
                algorithm: EdgeInterpolationAlgorithm::_Unknown(_),
                ..
            }
        )
    }

    /// Returns whether two resolved geospatial types agree on planar vs.
    /// geodesic semantics, known edge interpolation algorithm, and compatible
    /// CRS.
    #[must_use]
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Geometry { crs: a }, Self::Geometry { crs: b }) => a.is_compatible_with(b),
            (
                Self::Geography {
                    crs: a,
                    algorithm: alg_a,
                },
                Self::Geography {
                    crs: b,
                    algorithm: alg_b,
                },
            ) => {
                !matches!(alg_a, EdgeInterpolationAlgorithm::_Unknown(_))
                    && !matches!(alg_b, EdgeInterpolationAlgorithm::_Unknown(_))
                    && alg_a == alg_b
                    && a.is_compatible_with(b)
            }
            _ => false,
        }
    }
}

impl From<GeometryType> for GeospatialType {
    #[inline]
    fn from(geometry: GeometryType) -> Self {
        Self::Geometry(geometry)
    }
}

impl From<GeographyType> for GeospatialType {
    #[inline]
    fn from(geography: GeographyType) -> Self {
        Self::Geography(geography)
    }
}

impl fmt::Display for GeospatialType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.as_ref(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geospatial_type_accessors_conversions_and_display() {
        let g0 = GeospatialType::geometry(None);
        assert_eq!(g0.kind(), GeospatialKind::Geometry);
        assert!(g0.is_geometry());
        assert!(!g0.is_geography());
        assert_eq!(g0.crs(), None);
        assert_eq!(g0.algorithm(), None);
        assert_eq!(g0.to_string(), "Geometry");
        assert_eq!(g0.to_logical_type(), LogicalType::geometry(None));
        assert_eq!(
            GeospatialType::from_logical_type(&LogicalType::geometry(None)),
            Some(g0.clone())
        );

        let g1 = GeospatialType::from(GeometryType {
            crs: Some("EPSG:3857".to_string()),
        });
        assert_eq!(g1.crs(), Some("EPSG:3857"));
        assert_eq!(g1.to_string(), "Geometry(EPSG:3857)");

        let gg0 = GeospatialType::geography(None, None);
        assert_eq!(gg0.kind(), GeospatialKind::Geography);
        assert!(gg0.is_geography());
        assert!(!gg0.is_geometry());
        assert_eq!(gg0.to_string(), "Geography");

        let gg1 = GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY));
        assert_eq!(gg1.algorithm(), Some(EdgeInterpolationAlgorithm::KARNEY));
        assert_eq!(gg1.to_string(), "Geography(KARNEY)");

        let gg2 = GeospatialType::geography(Some("OGC:CRS84".to_string()), None);
        assert_eq!(gg2.to_string(), "Geography(OGC:CRS84)");

        let gg3 = GeospatialType::from(GeographyType {
            crs: Some("OGC:CRS84".to_string()),
            algorithm: Some(EdgeInterpolationAlgorithm::VINCENTY),
        });
        assert_eq!(gg3.to_string(), "Geography(OGC:CRS84, VINCENTY)");
        assert_eq!(
            GeospatialType::from_logical_type(&gg3.to_logical_type()),
            Some(gg3)
        );
        assert_eq!(
            GeospatialType::from_logical_type(&LogicalType::String),
            None
        );
    }
}
