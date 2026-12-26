//! Bounding-box validation, wraparound-aware interval intersection, and
//! row-level ISO WKB bounding-box evaluation.

use par1_format::errors::{ParquetError, Result};
use par1_format::geospatial::BoundingBox;

use super::GeospatialKind;
use super::wkb::{
    AxisRange, CoordinateBounds, MAX_WKB_DEPTH, WkbDimensions, WkbError, WkbGeometryType, WkbReader,
};

/// Outward longitude padding (in degrees) applied ONLY during row-group pruning
/// in [`geography_bbox_may_intersect`] (never during row-level evaluation).
///
/// Roughly 35 ULPs at `±180°` (~0.1 µm at the equator): wide enough to absorb
/// 1-ULP rounding loss in external writers' circular longitude-arc mergers and
/// seam canonicalization between `-180°` and `+180°` while keeping pruning
/// precision effectively unchanged.
const GEOGRAPHY_RG_LON_EPSILON: f64 = 1e-12;

#[inline]
const fn is_finite_pair((lo, hi): (f64, f64)) -> bool {
    lo.is_finite() && hi.is_finite()
}

#[inline]
const fn is_valid_normal_pair((lo, hi): (f64, f64)) -> bool {
    lo.is_finite() && hi.is_finite() && lo <= hi
}

/// Validates a caller-supplied query [`BoundingBox`].
///
/// `xmin`, `xmax`, `ymin`, `ymax`, and any optional `Z` or `M` bounds must be
/// finite, with `ymin <= ymax`, `zmin <= zmax`, and `mmin <= mmax`. For `X`
/// only, `xmin > xmax` is valid and denotes an antimeridian wraparound query
/// matching `x >= xmin || x <= xmax`.
///
/// # Errors
///
/// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if any
/// coordinate is `NaN` or infinite, or if `Y`, `Z`, or `M` is inverted.
pub fn validate_query_bbox(bbox: &BoundingBox) -> Result<()> {
    let (xmin, xmax) = bbox.x_range();
    if !is_finite_pair((xmin, xmax)) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Query bounding box X range ({xmin}, {xmax}) must be finite"
        )));
    }
    let (ymin, ymax) = bbox.y_range();
    if !is_valid_normal_pair((ymin, ymax)) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Query bounding box Y range ({ymin}, {ymax}) must be finite with ymin <= ymax"
        )));
    }
    if let Some((zmin, zmax)) = bbox.z_range()
        && !is_valid_normal_pair((zmin, zmax))
    {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Query bounding box Z range ({zmin}, {zmax}) must be finite with zmin <= zmax"
        )));
    }
    if let Some((mmin, mmax)) = bbox.m_range()
        && !is_valid_normal_pair((mmin, mmax))
    {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Query bounding box M range ({mmin}, {mmax}) must be finite with mmin <= mmax"
        )));
    }
    Ok(())
}

#[inline]
fn is_valid_query_bbox(bbox: &BoundingBox) -> bool {
    is_finite_pair(bbox.x_range())
        && is_valid_normal_pair(bbox.y_range())
        && bbox.z_range().is_none_or(is_valid_normal_pair)
        && bbox.m_range().is_none_or(is_valid_normal_pair)
}

#[inline]
fn ranges_intersect((a_min, a_max): (f64, f64), (b_min, b_max): (f64, f64)) -> bool {
    a_min <= b_max && b_min <= a_max
}

/// Exact 4-case closed-interval intersection for `X` ranges where `min > max`
/// represents the antimeridian wraparound union `(-inf, max] U [min, +inf)`.
#[inline]
fn x_ranges_intersect((a_min, a_max): (f64, f64), (b_min, b_max): (f64, f64)) -> bool {
    let a_wraps = a_min > a_max;
    let b_wraps = b_min > b_max;
    match (a_wraps, b_wraps) {
        (false, false) => a_min <= b_max && b_min <= a_max,
        // `a` excludes only the open gap `(a_max, a_min)`.
        (true, false) => b_min <= a_max || b_max >= a_min,
        // `b` excludes only the open gap `(b_max, b_min)`.
        (false, true) => a_min <= b_max || a_max >= b_min,
        // Both wrap around `±inf` (and `±180°`) and therefore always overlap.
        (true, true) => true,
    }
}

/// Closed-interval intersection for geographic longitudes treating `-180.0` and
/// `+180.0` as the same antimeridian seam.
///
/// Assumes `a` lies within `[-180.0, 180.0]` (either normal `a.0 <= a.1` or
/// antimeridian-wrapped `a.0 > a.1`).
#[inline]
fn geography_x_ranges_intersect(a: (f64, f64), b: (f64, f64)) -> bool {
    if x_ranges_intersect(a, b) {
        return true;
    }
    // A wrapped `a` (`a.0 > a.1`) already includes both `-180.0` and `+180.0`
    // and therefore already matched via `x_ranges_intersect` if `b` touches
    // either seam. For non-wrapped `a`, equate `-180.0` and `+180.0`.
    (a.0 == -180.0 && x_ranges_intersect((180.0, 180.0), b))
        || (a.1 == 180.0 && x_ranges_intersect((-180.0, -180.0), b))
}

/// Widens a validated `GEOGRAPHY` longitude arc `[lo, hi]` (`lo, hi ∈ [-180, 180]`)
/// outward by [`GEOGRAPHY_RG_LON_EPSILON`] on the circular `[-180, 180]` domain.
#[inline]
fn widen_geography_lon_range((lo, hi): (f64, f64)) -> (f64, f64) {
    let lo_pad = lo - GEOGRAPHY_RG_LON_EPSILON;
    let hi_pad = hi + GEOGRAPHY_RG_LON_EPSILON;
    if lo <= hi {
        if hi_pad - lo_pad >= 360.0 {
            (-180.0, 180.0)
        } else if lo_pad < -180.0 {
            let lo_wrapped = lo_pad + 360.0;
            if lo_wrapped <= hi_pad {
                (-180.0, 180.0)
            } else {
                (lo_wrapped, hi_pad)
            }
        } else if hi_pad > 180.0 {
            let hi_wrapped = hi_pad - 360.0;
            if lo_pad <= hi_wrapped {
                (-180.0, 180.0)
            } else {
                (lo_pad, hi_wrapped)
            }
        } else {
            (lo_pad, hi_pad)
        }
    } else if lo_pad <= hi_pad {
        (-180.0, 180.0)
    } else {
        (lo_pad, hi_pad)
    }
}

#[inline]
fn bbox_may_intersect_yzm(stats: &BoundingBox, query: &BoundingBox) -> bool {
    if !ranges_intersect(stats.y_range(), query.y_range()) {
        return false;
    }
    if let Some(qz) = query.z_range()
        && let Some(sz) = stats.z_range()
        && is_valid_normal_pair(sz)
        && !ranges_intersect(sz, qz)
    {
        return false;
    }
    if let Some(qm) = query.m_range()
        && let Some(sm) = stats.m_range()
        && is_valid_normal_pair(sm)
        && !ranges_intersect(sm, qm)
    {
        return false;
    }
    true
}

/// Returns whether a planar `GEOMETRY` column chunk's `stats` [`BoundingBox`]
/// may intersect `query`.
///
/// This check is fail-closed: it returns `true` (cannot prune) if `query` is
/// invalid (non-finite `X`/`Y`/`Z`/`M` or inverted `Y`/`Z`/`M`) or if `stats`
/// has non-finite `X`/`Y` bounds or inverted `ymin > ymax`.
///
/// - Supports `xmin > xmax` antimeridian wraparound on `stats`, `query`, or
///   both.
/// - If `query` includes a `Z` (respectively `M`) range and `stats` carries a
///   valid finite `Z` (respectively `M`) range that is disjoint from `query`,
///   returns `false`. If `stats` omits `Z`/`M` or carries invalid `Z`/`M`
///   bounds, that axis fails closed (`true`).
#[must_use]
pub fn geometry_bbox_may_intersect(stats: &BoundingBox, query: &BoundingBox) -> bool {
    if !is_valid_query_bbox(query) {
        return true;
    }
    if !is_finite_pair(stats.x_range()) || !is_valid_normal_pair(stats.y_range()) {
        return true;
    }
    x_ranges_intersect(stats.x_range(), query.x_range()) && bbox_may_intersect_yzm(stats, query)
}

/// Returns whether a `GEOGRAPHY` column chunk's `stats` [`BoundingBox`] may
/// intersect `query`.
///
/// In addition to all fail-closed checks of [`geometry_bbox_may_intersect`],
/// fails closed (`true`) if `stats` falls outside the geographic coordinate
/// domain `X ∈ [-180, 180]`, `Y ∈ [-90, 90]`.
///
/// For row-group pruning soundness, this function widens the chunk's longitude
/// arc outward by `1e-12°` on the circular `[-180, 180]` domain and equates
/// `-180.0` with `+180.0` on the antimeridian seam, absorbing external writers'
/// circular longitude-arc rounding and seam canonicalization without affecting
/// row-level exactness in [`wkb_matches_bbox`].
#[must_use]
pub fn geography_bbox_may_intersect(stats: &BoundingBox, query: &BoundingBox) -> bool {
    if !is_valid_query_bbox(query) {
        return true;
    }
    let (xmin, xmax) = stats.x_range();
    let (ymin, ymax) = stats.y_range();
    if !((-180.0..=180.0).contains(&xmin)
        && (-180.0..=180.0).contains(&xmax)
        && (-90.0..=90.0).contains(&ymin)
        && (-90.0..=90.0).contains(&ymax)
        && ymin <= ymax)
    {
        return true;
    }
    let widened_x = widen_geography_lon_range((xmin, xmax));
    geography_x_ranges_intersect(widened_x, query.x_range()) && bbox_may_intersect_yzm(stats, query)
}

/// Returns whether `geospatial_types` is present, non-empty, and contains only
/// ISO WKB `Point` (`1`, `1001`, `2001`, `3001`) or `MultiPoint` (`4`, `1004`,
/// `2004`, `3004`) type codes.
///
/// Returns `false` when `types` is `None` or empty (unknown types), or when any
/// code is a line, polygon, geometry collection, or unrecognized code.
#[must_use]
pub fn is_point_only_geospatial_types(types: Option<&[i32]>) -> bool {
    match types {
        Some(codes) if !codes.is_empty() => codes
            .iter()
            .all(|&code| matches!(code, 1 | 1001 | 2001 | 3001 | 4 | 1004 | 2004 | 3004)),
        _ => false,
    }
}

/// Evaluates whether a single non-null ISO WKB value matches a `query`
/// [`BoundingBox`].
///
/// # Semantics
///
/// - **Component-wise evaluation**: `Multi*` and `GeometryCollection` values
///   match if any primitive component (`Point`, `LineString`, `Polygon`)
///   intersects `query`. This matches wraparound `X` row-group pruning on
///   spec-compliant `GEOMETRY` files (including multi-part geometries spanning
///   opposite sides of the antimeridian gap).
/// - **Empty geometries**: valid empty ISO WKB values (`POINT (NaN NaN)`,
///   `POINT (1 NaN)`, `LINESTRING EMPTY`, `POLYGON EMPTY`, empty collections)
///   return `false`.
/// - **Z / M axes**: if `query` specifies `Z` (respectively `M`), a component
///   matches only if it carries a `Z` (respectively `M`) bound intersecting
///   `query` (2D or all-`NaN`-`Z`/`M` components return `false`).
/// - **Fail-closed on corrupt WKB or `±Inf`**: invalid or truncated WKB,
///   mismatched child Z/M dimensions inside `Multi*` or `GeometryCollection`,
///   trailing bytes, depth above [`MAX_WKB_DEPTH`], invalid `query`, or `±Inf`
///   in `X`/`Y` (including partial `Inf`/`NaN` coordinates such as
///   `POINT (Inf NaN)`) returns `true` (never drops rows that row-group pruning
///   kept).
/// - **`GEOGRAPHY` soundness** (`kind == GeospatialKind::Geography`): evaluates
///   `Point`, `MultiPoint`, and point-only `GeometryCollection` values exactly
///   (equating `-180.0` and `+180.0` on the antimeridian seam, with no
///   longitude padding), fails closed (`true`) on out-of-domain coordinates
///   outside `[-180, 180] × [-90, 90]`, returns `false` for empty geometries,
///   and fails closed (`true`) on any non-empty or non-finite `LineString` or
///   `Polygon` component (so geodesic arc bulges, antimeridian edges, and
///   pole-enclosing polygons are never falsely dropped).
#[must_use]
pub fn wkb_matches_bbox(wkb: &[u8], query: &BoundingBox, kind: GeospatialKind) -> bool {
    if !is_valid_query_bbox(query) {
        return true;
    }
    let mut reader = WkbReader::new(wkb);
    match eval_wkb(&mut reader, 0, None, None, query, kind) {
        Ok(true) | Err(_) => true,
        // If no component matched, trailing bytes invalidate the WKB -> fail closed.
        Ok(false) => !reader.is_empty(),
    }
}

fn eval_wkb(
    reader: &mut WkbReader<'_>,
    depth: usize,
    expected_base: Option<WkbGeometryType>,
    expected_dims: Option<WkbDimensions>,
    query: &BoundingBox,
    kind: GeospatialKind,
) -> std::result::Result<bool, WkbError> {
    if depth > MAX_WKB_DEPTH {
        return Err(WkbError::MaxDepthExceeded);
    }
    let header = reader.read_header()?;
    if let Some(expected) = expected_base
        && header.geometry_type != expected
    {
        return Err(WkbError::UnexpectedChildType);
    }
    if let Some(expected) = expected_dims
        && header.dimensions != expected
    {
        return Err(WkbError::InconsistentDims);
    }
    match header.geometry_type {
        WkbGeometryType::Point => {
            let mut bounds = CoordinateBounds::default();
            reader.read_coords_into(1, header.dimensions, header.little_endian, &mut bounds)?;
            Ok(component_matches_bbox(&bounds, query, kind))
        }
        WkbGeometryType::LineString => {
            let n_coords = reader.read_u32(header.little_endian)?;
            let mut bounds = CoordinateBounds::default();
            reader.read_coords_into(
                n_coords,
                header.dimensions,
                header.little_endian,
                &mut bounds,
            )?;
            match kind {
                GeospatialKind::Geography => {
                    Ok(bounds.has_non_finite_xy() || !bounds.is_xy_empty())
                }
                GeospatialKind::Geometry => Ok(component_matches_bbox(
                    &bounds,
                    query,
                    GeospatialKind::Geometry,
                )),
            }
        }
        WkbGeometryType::Polygon => {
            let mut bounds = CoordinateBounds::default();
            reader.read_polygon_into(header.dimensions, header.little_endian, &mut bounds)?;
            match kind {
                GeospatialKind::Geography => {
                    Ok(bounds.has_non_finite_xy() || !bounds.is_xy_empty())
                }
                GeospatialKind::Geometry => Ok(component_matches_bbox(
                    &bounds,
                    query,
                    GeospatialKind::Geometry,
                )),
            }
        }
        WkbGeometryType::MultiPoint
        | WkbGeometryType::MultiLineString
        | WkbGeometryType::MultiPolygon
        | WkbGeometryType::GeometryCollection => {
            let num_parts = reader.read_u32(header.little_endian)?;
            reader.check_min_bytes(num_parts, 5)?;
            let child_expected = header.geometry_type.expected_child_type();
            for _ in 0..num_parts {
                if eval_wkb(
                    reader,
                    depth + 1,
                    child_expected,
                    Some(header.dimensions),
                    query,
                    kind,
                )? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

fn component_matches_bbox(
    bounds: &CoordinateBounds,
    query: &BoundingBox,
    kind: GeospatialKind,
) -> bool {
    let (x_range, y_range) = match (bounds.x, bounds.y) {
        // Check `NonFinite` before `Empty` so partial non-finite coordinates
        // like `POINT (Inf NaN)` fail closed instead of dropping rows.
        (AxisRange::NonFinite, _) | (_, AxisRange::NonFinite) => return true,
        (AxisRange::Empty, _) | (_, AxisRange::Empty) => return false,
        (
            AxisRange::Finite {
                min: xmin,
                max: xmax,
            },
            AxisRange::Finite {
                min: ymin,
                max: ymax,
            },
        ) => ((xmin, xmax), (ymin, ymax)),
    };
    match kind {
        GeospatialKind::Geography => {
            // Out-of-domain geographic coordinates fail closed, matching
            // `geography_bbox_may_intersect`.
            if x_range.0 < -180.0 || x_range.1 > 180.0 || y_range.0 < -90.0 || y_range.1 > 90.0 {
                return true;
            }
            if !geography_x_ranges_intersect(x_range, query.x_range())
                || !ranges_intersect(y_range, query.y_range())
            {
                return false;
            }
        }
        GeospatialKind::Geometry => {
            if !x_ranges_intersect(x_range, query.x_range())
                || !ranges_intersect(y_range, query.y_range())
            {
                return false;
            }
        }
    }
    if let Some(qz) = query.z_range() {
        match bounds.z {
            AxisRange::Empty => return false,
            // Non-finite Z cannot be excluded on Z; continue checking M so
            // row-level evaluation stays consistent with chunk-level pruning
            // (where Z is omitted while finite M is still emitted).
            AxisRange::NonFinite => {}
            AxisRange::Finite { min, max } => {
                if !ranges_intersect((min, max), qz) {
                    return false;
                }
            }
        }
    }
    if let Some(qm) = query.m_range() {
        match bounds.m {
            AxisRange::Empty => return false,
            AxisRange::NonFinite => {}
            AxisRange::Finite { min, max } => {
                if !ranges_intersect((min, max), qm) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::wkb::test_helpers::*;
    use super::*;

    #[test]
    fn validate_query_bbox_accepts_valid_and_rejects_invalid() {
        assert!(validate_query_bbox(&BoundingBox::new(0.0, 10.0, -5.0, 5.0)).is_ok());
        // Wraparound X is valid on queries.
        assert!(validate_query_bbox(&BoundingBox::new(170.0, -170.0, -5.0, 5.0)).is_ok());
        // Valid Z and M ranges.
        assert!(
            validate_query_bbox(
                &BoundingBox::new(0.0, 1.0, 0.0, 1.0)
                    .with_z_range(-10.0, 10.0)
                    .with_m_range(0.0, 0.0)
            )
            .is_ok()
        );
        // -0.0 and +0.0 bounds are valid.
        assert!(validate_query_bbox(&BoundingBox::new(-0.0, 0.0, 0.0, -0.0)).is_ok());

        // Invalid X/Y/Z/M cases.
        let invalid_cases = [
            BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0),
            BoundingBox::new(0.0, f64::INFINITY, 0.0, 1.0),
            BoundingBox::new(0.0, 1.0, f64::NEG_INFINITY, 1.0),
            BoundingBox::new(0.0, 1.0, 0.0, f64::NAN),
            BoundingBox::new(0.0, 1.0, 5.0, 4.0), // inverted Y
            BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_z_range(2.0, 1.0),
            BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_z_range(f64::NAN, 1.0),
            BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_z_range(0.0, f64::INFINITY),
            BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_m_range(2.0, 1.0),
            BoundingBox::new(0.0, 1.0, 0.0, 1.0).with_m_range(f64::NEG_INFINITY, 1.0),
        ];
        for bad in invalid_cases {
            assert!(
                validate_query_bbox(&bad).is_err(),
                "expected err for {bad:?}"
            );
        }
    }

    #[test]
    fn geometry_bbox_may_intersect_handles_all_four_wraparound_cases_and_boundaries() {
        // Normal vs normal.
        let stats = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
        assert!(geometry_bbox_may_intersect(
            &stats,
            &BoundingBox::new(5.0, 15.0, 5.0, 15.0)
        ));
        assert!(
            GeospatialKind::Geometry
                .bbox_may_intersect(&stats, &BoundingBox::new(10.0, 20.0, 10.0, 20.0))
        );
        assert!(!geometry_bbox_may_intersect(
            &stats,
            &BoundingBox::new(10.01, 20.0, 0.0, 10.0)
        ));
        assert!(!geometry_bbox_may_intersect(
            &stats,
            &BoundingBox::new(0.0, 10.0, -5.0, -0.01)
        ));

        // Wrapped stats (gap (-170, 170)) vs normal query.
        let wrapped_stats = BoundingBox::new(170.0, -170.0, -10.0, 10.0);
        assert!(!geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(-169.9, 169.9, 0.0, 5.0)
        ));
        assert!(geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(-170.0, 0.0, 0.0, 5.0)
        ));
        assert!(geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(0.0, 170.0, 0.0, 5.0)
        ));
        assert!(geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(175.0, 180.0, 0.0, 5.0)
        ));
        assert!(geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(-180.0, -175.0, 0.0, 5.0)
        ));
        assert!(!geometry_bbox_may_intersect(
            &wrapped_stats,
            &BoundingBox::new(175.0, 180.0, 11.0, 20.0)
        ));

        // Normal stats vs wrapped query (gap (-170, 170)).
        let wrapped_query = BoundingBox::new(170.0, -170.0, -10.0, 10.0);
        assert!(!geometry_bbox_may_intersect(
            &BoundingBox::new(-10.0, 10.0, 0.0, 5.0),
            &wrapped_query
        ));
        assert!(geometry_bbox_may_intersect(
            &BoundingBox::new(-170.0, 10.0, 0.0, 5.0),
            &wrapped_query
        ));
        assert!(geometry_bbox_may_intersect(
            &BoundingBox::new(-10.0, 170.0, 0.0, 5.0),
            &wrapped_query
        ));

        // Wrapped stats vs wrapped query: always overlap in X, still check Y.
        assert!(geometry_bbox_may_intersect(&wrapped_stats, &wrapped_query));
        assert!(!geometry_bbox_may_intersect(
            &BoundingBox::new(170.0, -170.0, 20.0, 30.0),
            &wrapped_query,
        ));
    }

    #[test]
    fn geometry_bbox_may_intersect_z_m_and_fail_closed() {
        let stats_3d = BoundingBox::new(0.0, 10.0, 0.0, 10.0)
            .with_z_range(100.0, 200.0)
            .with_m_range(1.0, 5.0);
        // 2D query against 3D/4D stats ignores Z/M.
        assert!(geometry_bbox_may_intersect(
            &stats_3d,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0)
        ));
        // Overlapping vs disjoint Z/M.
        assert!(geometry_bbox_may_intersect(
            &stats_3d,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_z_range(200.0, 300.0)
        ));
        assert!(!geometry_bbox_may_intersect(
            &stats_3d,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_z_range(201.0, 300.0)
        ));
        assert!(!geometry_bbox_may_intersect(
            &stats_3d,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_m_range(6.0, 10.0)
        ));

        // 3D/4D query against 2D stats fails closed on missing Z/M.
        let stats_2d = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
        assert!(geometry_bbox_may_intersect(
            &stats_2d,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0)
                .with_z_range(100.0, 200.0)
                .with_m_range(1.0, 5.0)
        ));

        // Fail-closed on corrupt stats (NaN, ±Inf, inverted Y).
        let q = BoundingBox::new(100.0, 200.0, 100.0, 200.0);
        assert!(geometry_bbox_may_intersect(
            &BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0),
            &q
        ));
        assert!(geometry_bbox_may_intersect(
            &BoundingBox::new(0.0, f64::INFINITY, 0.0, 1.0),
            &q
        ));
        assert!(geometry_bbox_may_intersect(
            &BoundingBox::new(0.0, 1.0, 5.0, 1.0),
            &q
        ));

        // Corrupt stats Z fails closed on Z but still excludes on disjoint M.
        let bad_z = BoundingBox::new(0.0, 10.0, 0.0, 10.0)
            .with_z_range(10.0, 5.0) // inverted Z
            .with_m_range(1.0, 2.0);
        assert!(geometry_bbox_may_intersect(
            &bad_z,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_z_range(100.0, 200.0)
        ));
        assert!(!geometry_bbox_may_intersect(
            &bad_z,
            &BoundingBox::new(0.0, 10.0, 0.0, 10.0)
                .with_z_range(100.0, 200.0)
                .with_m_range(5.0, 6.0)
        ));

        // Invalid query Z/M must fail closed even when X/Y or Z are disjoint.
        let disjoint_xy_bad_z =
            BoundingBox::new(100.0, 200.0, 100.0, 200.0).with_z_range(f64::NAN, 1.0);
        let disjoint_xy_bad_m =
            BoundingBox::new(100.0, 200.0, 100.0, 200.0).with_m_range(10.0, 5.0);
        let disjoint_z_bad_m = BoundingBox::new(0.0, 10.0, 0.0, 10.0)
            .with_z_range(500.0, 600.0)
            .with_m_range(0.0, f64::INFINITY);
        for invalid_q in [disjoint_xy_bad_z, disjoint_xy_bad_m, disjoint_z_bad_m] {
            assert!(geometry_bbox_may_intersect(&stats_3d, &invalid_q));
            assert!(GeospatialKind::Geography.bbox_may_intersect(&stats_3d, &invalid_q));
        }
    }

    #[test]
    fn geography_bbox_may_intersect_validates_lon_lat_domain() {
        let q = BoundingBox::new(-10.0, 10.0, -10.0, 10.0);
        // Valid wrapped geography bbox disjoint from query -> false.
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(170.0, -170.0, -10.0, 10.0),
            &q
        ));
        // Out-of-domain stats -> fail closed (true) even if numerically disjoint.
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(200.0, 210.0, 0.0, 5.0),
            &q
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(20.0, 30.0, 91.0, 95.0),
            &q
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(20.0, 30.0, -91.0, -80.0),
            &q
        ));
        // Inverted Y inside [-90, 90] -> fail closed.
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(20.0, 30.0, 10.0, 5.0),
            &q
        ));
    }

    #[test]
    fn geography_bbox_may_intersect_seam_and_rg_lon_epsilon() {
        // Antimeridian seam canonicalization (-180 ≡ +180):
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(-180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(179.0, 180.0, -1.0, 1.0),
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(170.0, 180.0, 0.0, 0.0),
            &BoundingBox::new(-180.0, -179.0, -1.0, 1.0),
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(180.0, 180.0, 0.0, 0.0),
            &BoundingBox::new(-180.0, -179.0, -1.0, 1.0),
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(-180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(180.0, 180.0, 0.0, 0.0),
        ));
        // Disjoint from seam still prunes:
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(-180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(179.0, 179.9999, -1.0, 1.0),
        ));

        // 1-ULP under-covering bbox absorption on both non-wrapped and wrapped arcs:
        let x_after_10 = 10.0_f64.next_up();
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(-10.0, 10.0, 0.0, 0.0),
            &BoundingBox::new(x_after_10, 11.0, -1.0, 1.0),
        ));
        let x_after_neg170 = (-170.0_f64).next_up();
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(170.0, -170.0, 0.0, 0.0),
            &BoundingBox::new(x_after_neg170, -169.0, -1.0, 1.0),
        ));

        // Precision beyond 1e-12° still prunes:
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(0.0, 0.0, 0.0, 0.0),
            &BoundingBox::new(5e-10, 5e-10, 0.0, 0.0),
        ));
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(175.0, -175.0, 0.0, 0.0),
            &BoundingBox::new(-10.0, 10.0, -10.0, 10.0),
        ));

        // Near-full-circle non-wrapped and wrapped arcs widen cleanly to full circle:
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(-180.0, 180.0 - 1e-13, 0.0, 0.0),
            &BoundingBox::new(180.0 - 5e-14, 180.0 - 1e-14, 0.0, 0.0),
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(1e-13, 0.0, 0.0, 0.0),
            &BoundingBox::new(5e-14, 5e-14, 0.0, 0.0),
        ));

        // Exact seam hit after subtracting epsilon (`lo_pad == -180.0`):
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(-180.0 + GEOGRAPHY_RG_LON_EPSILON, -170.0, 0.0, 0.0),
            &BoundingBox::new(180.0, 180.0, 0.0, 0.0),
        ));

        // Disjoint Z / M still prune on geography_bbox_may_intersect:
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_z_range(0.0, 10.0),
            &BoundingBox::new(0.0, 5.0, 0.0, 5.0).with_z_range(20.0, 30.0),
        ));
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_m_range(0.0, 10.0),
            &BoundingBox::new(0.0, 5.0, 0.0, 5.0).with_m_range(20.0, 30.0),
        ));
    }

    #[test]
    fn is_point_only_geospatial_types_rules() {
        assert!(!is_point_only_geospatial_types(None));
        assert!(!is_point_only_geospatial_types(Some(&[])));
        assert!(is_point_only_geospatial_types(Some(&[
            1, 4, 1001, 1004, 2001, 2004, 3001, 3004
        ])));
        for non_point in [0, -1001, 2, 3, 5, 6, 7, 1002, 1007, 2007, 3007, 4001] {
            assert!(
                !is_point_only_geospatial_types(Some(&[1, non_point])),
                "code {non_point} must not be point-only"
            );
        }
    }

    #[test]
    fn wkb_matches_bbox_component_wise_and_geography_soundness() {
        let q = BoundingBox::new(-10.0, 10.0, -10.0, 10.0);

        // MultiPoint spanning opposite sides of the gap: component-wise evaluation
        // returns false (matching wrapped chunk bbox [175, -175]).
        let mp = wkb_collection(
            4,
            0,
            &[
                wkb_point(&[175.0, 0.0], 0, true),
                wkb_point(&[-175.0, 0.0], 0, false),
            ],
            true,
        );
        assert!(!GeospatialKind::Geometry.wkb_matches_bbox(&mp, &q));
        assert!(!GeospatialKind::Geography.wkb_matches_bbox(&mp, &q));
        assert!(wkb_matches_bbox(
            &mp,
            &BoundingBox::new(170.0, -170.0, -5.0, 5.0),
            GeospatialKind::Geometry,
        ));

        // Empty geometries return false for both Geometry and Geography.
        assert!(!wkb_matches_bbox(
            &wkb_point(&[f64::NAN, f64::NAN], 0, true),
            &q,
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_point(&[1.0, f64::NAN], 0, true),
            &q,
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_linestring(&[], 0, true),
            &q,
            GeospatialKind::Geometry
        ));
        assert!(!wkb_matches_bbox(
            &wkb_linestring(&[], 0, true),
            &q,
            GeospatialKind::Geography
        ));
        assert!(!wkb_matches_bbox(
            &wkb_polygon(&[], 0, true),
            &q,
            GeospatialKind::Geography
        ));
        assert!(!wkb_matches_bbox(
            &wkb_collection(7, 0, &[], true),
            &q,
            GeospatialKind::Geography,
        ));

        // Non-empty LineString / Polygon far away: false for Geometry, fail-closed true for Geography.
        let far_line = wkb_linestring(&[&[50.0, 50.0], &[60.0, 60.0]], 0, true);
        let far_poly = wkb_polygon(
            &[&[&[50.0, 50.0], &[60.0, 50.0], &[60.0, 60.0], &[50.0, 50.0]]],
            0,
            true,
        );
        assert!(!wkb_matches_bbox(&far_line, &q, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&far_line, &q, GeospatialKind::Geography));
        assert!(!wkb_matches_bbox(&far_poly, &q, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&far_poly, &q, GeospatialKind::Geography));

        // Point-only GeometryCollection is exact for Geography; adding a non-empty line fails closed.
        let gc_points = wkb_collection(
            7,
            0,
            &[
                wkb_point(&[50.0, 50.0], 0, true),
                wkb_linestring(&[], 0, true),
            ],
            true,
        );
        assert!(!wkb_matches_bbox(&gc_points, &q, GeospatialKind::Geography));
        let gc_with_line =
            wkb_collection(7, 0, &[wkb_point(&[50.0, 50.0], 0, true), far_line], true);
        assert!(wkb_matches_bbox(
            &gc_with_line,
            &q,
            GeospatialKind::Geography
        ));
    }

    #[test]
    fn wkb_matches_bbox_z_m_inf_and_corrupt_tails() {
        let q_3d = BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_z_range(5.0, 15.0);
        // 2D point and all-NaN-Z point do not match a 3D query.
        assert!(!wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0], 0, true),
            &q_3d,
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0, f64::NAN], 1000, true),
            &q_3d,
            GeospatialKind::Geometry,
        ));
        assert!(wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0, 10.0], 1000, true),
            &q_3d,
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0, 20.0], 1000, true),
            &q_3d,
            GeospatialKind::Geometry,
        ));

        // ±Inf in X/Y fails closed.
        assert!(wkb_matches_bbox(
            &wkb_point(&[f64::INFINITY, 100.0], 0, true),
            &q_3d,
            GeospatialKind::Geometry,
        ));

        // ±Inf in Z fails closed on Z, but still rejects if M is disjoint
        // (consistent with WkbGeometryBounder omitting Z and emitting finite M).
        let q_zm = BoundingBox::new(0.0, 10.0, 0.0, 10.0)
            .with_z_range(0.0, 10.0)
            .with_m_range(0.0, 10.0);
        assert!(wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0, f64::INFINITY, 5.0], 3000, true),
            &q_zm,
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_point(&[5.0, 5.0, f64::INFINITY, 100.0], 3000, true),
            &q_zm,
            GeospatialKind::Geometry,
        ));

        // Corrupt WKB and trailing bytes after non-matching geometry fail closed.
        let mut far_with_tail = wkb_point(&[50.0, 50.0], 0, true);
        far_with_tail.push(0xff);
        assert!(wkb_matches_bbox(
            &far_with_tail,
            &q_3d,
            GeospatialKind::Geometry
        ));
        assert!(wkb_matches_bbox(&[], &q_3d, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(
            &[0x02, 1, 0, 0, 0],
            &q_3d,
            GeospatialKind::Geometry
        ));

        // Non-matching first child followed by corrupt second child fails closed.
        let corrupt_mp = wkb_collection(
            4,
            0,
            &[wkb_point(&[50.0, 50.0], 0, true), vec![0x01, 1, 0]],
            true,
        );
        assert!(wkb_matches_bbox(
            &corrupt_mp,
            &q_3d,
            GeospatialKind::Geometry
        ));

        // Excessive nesting depth fails closed without stack overflow.
        let mut deep = wkb_point(&[50.0, 50.0], 0, true);
        for _ in 0..=MAX_WKB_DEPTH {
            deep = wkb_collection(7, 0, &[deep], true);
        }
        assert!(wkb_matches_bbox(&deep, &q_3d, GeospatialKind::Geometry));
    }

    #[test]
    fn wkb_matches_bbox_geography_seam_out_of_range_inf_nan_and_inconsistent_dims() {
        // Geography antimeridian seam (-180 ≡ +180) is exact (no 1e-12 padding at row level).
        let pt_neg180 = wkb_point(&[-180.0, 0.0], 0, true);
        let pt_pos180 = wkb_point(&[180.0, 0.0], 0, true);
        let q_east = BoundingBox::new(179.0, 180.0, -1.0, 1.0);
        let q_west = BoundingBox::new(-180.0, -179.0, -1.0, 1.0);
        assert!(wkb_matches_bbox(
            &pt_neg180,
            &q_east,
            GeospatialKind::Geography
        ));
        assert!(wkb_matches_bbox(
            &pt_pos180,
            &q_west,
            GeospatialKind::Geography
        ));
        assert!(wkb_matches_bbox(
            &pt_pos180,
            &q_east,
            GeospatialKind::Geography
        ));
        assert!(wkb_matches_bbox(
            &pt_neg180,
            &q_west,
            GeospatialKind::Geography
        ));
        // Planar GEOMETRY does NOT equate -180 and +180.
        assert!(!wkb_matches_bbox(
            &pt_neg180,
            &q_east,
            GeospatialKind::Geometry
        ));
        assert!(!wkb_matches_bbox(
            &pt_pos180,
            &q_west,
            GeospatialKind::Geometry
        ));
        // No epsilon at row level for GEOGRAPHY:
        assert!(!wkb_matches_bbox(
            &wkb_point(&[0.0, 0.0], 0, true),
            &BoundingBox::new(5e-10, 5e-10, 0.0, 0.0),
            GeospatialKind::Geography,
        ));
        assert!(!wkb_matches_bbox(
            &wkb_point(&[0.0, 0.0], 0, true),
            &BoundingBox::new(1e-13, 1e-13, 0.0, 0.0),
            GeospatialKind::Geography,
        ));
        assert!(!wkb_matches_bbox(
            &pt_neg180,
            &BoundingBox::new(179.0, 179.999_999_999_999, -1.0, 1.0),
            GeospatialKind::Geography,
        ));

        // Out-of-range GEOGRAPHY points fail closed (true); planar GEOMETRY stays exact (false).
        let q_origin = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
        for (x, y) in [
            (517.25, 2.0),
            (200.0, 0.0),
            (-180.0001, 0.0),
            (0.0, 95.0),
            (0.0, -90.0001),
        ] {
            let pt = wkb_point(&[x, y], 0, true);
            assert!(
                wkb_matches_bbox(&pt, &q_origin, GeospatialKind::Geography),
                "GEOGRAPHY POINT({x} {y}) must fail closed"
            );
            assert!(
                !wkb_matches_bbox(&pt, &q_origin, GeospatialKind::Geometry),
                "GEOMETRY POINT({x} {y}) stays planar exact"
            );
        }

        // Partial non-finite coordinates (POINT(Inf NaN), POINT(NaN -Inf), LINESTRING(Inf NaN))
        // fail closed for both GEOMETRY and GEOGRAPHY.
        let inf_nan = wkb_point(&[f64::INFINITY, f64::NAN], 0, true);
        let nan_neginf = wkb_point(&[f64::NAN, f64::NEG_INFINITY], 0, true);
        let line_inf_nan = wkb_linestring(&[&[f64::INFINITY, f64::NAN]], 0, true);
        for wkb in [&inf_nan, &nan_neginf, &line_inf_nan] {
            assert!(wkb_matches_bbox(wkb, &q_origin, GeospatialKind::Geometry));
            assert!(wkb_matches_bbox(wkb, &q_origin, GeospatialKind::Geography));
        }

        // Heterogeneous Z/M collections are rejected as malformed and fail closed (true).
        let hetero_mp = wkb_collection(4, 0, &[wkb_point(&[50.0, 50.0, 10.0], 1000, true)], true);
        let hetero_gc = wkb_collection(
            7,
            0,
            &[
                wkb_point(&[50.0, 50.0, 10.0], 1000, true),
                wkb_point(&[50.0, 50.0, 20.0], 2000, true),
            ],
            true,
        );
        assert!(wkb_matches_bbox(
            &hetero_mp,
            &q_origin,
            GeospatialKind::Geometry
        ));
        assert!(wkb_matches_bbox(
            &hetero_gc,
            &q_origin,
            GeospatialKind::Geometry
        ));

        // Additional boundary cases: hi_pad == 180.0, degenerate [180, -180], POLYGON(((Inf NaN))),
        // and GeometryCollection Z containing 2D GeometryCollection EMPTY.
        let near_seam_box = BoundingBox::new(170.0, 180.0 - GEOGRAPHY_RG_LON_EPSILON, -1.0, 1.0);
        assert!(geography_bbox_may_intersect(
            &near_seam_box,
            &BoundingBox::new(-180.0, -180.0, 0.0, 0.0)
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(-180.0, -180.0, 0.0, 0.0)
        ));
        assert!(geography_bbox_may_intersect(
            &BoundingBox::new(180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(180.0, 180.0, 0.0, 0.0)
        ));
        assert!(!geography_bbox_may_intersect(
            &BoundingBox::new(180.0, -180.0, 0.0, 0.0),
            &BoundingBox::new(0.0, 10.0, 0.0, 0.0)
        ));
        // POLYGON(((Inf NaN))) fails closed for both GEOMETRY and GEOGRAPHY.
        let mut poly_inf_nan = Vec::new();
        poly_inf_nan.push(1u8);
        poly_inf_nan.extend_from_slice(&3u32.to_le_bytes()); // Polygon 2D
        poly_inf_nan.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        poly_inf_nan.extend_from_slice(&1u32.to_le_bytes()); // 1 vertex
        poly_inf_nan.extend_from_slice(&f64::INFINITY.to_le_bytes());
        poly_inf_nan.extend_from_slice(&f64::NAN.to_le_bytes());
        assert!(wkb_matches_bbox(
            &poly_inf_nan,
            &q_origin,
            GeospatialKind::Geometry
        ));
        assert!(wkb_matches_bbox(
            &poly_inf_nan,
            &q_origin,
            GeospatialKind::Geography
        ));
        // GeometryCollection Z containing a 2D GeometryCollection EMPTY is inconsistent -> fails closed.
        let gc_empty_2d = wkb_collection(7, 0, &[], true);
        let gc_z_with_2d_empty = wkb_collection(7, 1000, &[gc_empty_2d], true);
        assert!(wkb_matches_bbox(
            &gc_z_with_2d_empty,
            &q_origin,
            GeospatialKind::Geometry
        ));
    }

    #[test]
    fn wkb_matches_bbox_multipart_and_partial_nan_geometries() {
        let wkb_polygon_2d = |rings: &[&[(f64, f64)]]| -> Vec<u8> {
            let mut b = Vec::new();
            b.push(1u8);
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&(rings.len() as u32).to_le_bytes());
            for ring in rings {
                b.extend_from_slice(&(ring.len() as u32).to_le_bytes());
                for &(x, y) in *ring {
                    b.extend_from_slice(&x.to_le_bytes());
                    b.extend_from_slice(&y.to_le_bytes());
                }
            }
            b
        };

        let q_gap = BoundingBox::new(4.0, 6.0, 4.0, 6.0);
        let q_low = BoundingBox::new(0.0, 1.0, 0.0, 1.0);
        let q_high = BoundingBox::new(9.0, 11.0, 9.0, 11.0);

        // MultiLineString (code 5): components on opposite sides of [4, 6]^2 reject the gap.
        let mls = wkb_collection(
            5,
            0,
            &[
                wkb_linestring(&[&[0.0, 0.0], &[1.0, 1.0]], 0, true),
                wkb_linestring(&[&[9.0, 9.0], &[10.0, 10.0]], 0, false),
            ],
            true,
        );
        assert!(!wkb_matches_bbox(&mls, &q_gap, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&mls, &q_low, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&mls, &q_high, GeospatialKind::Geometry));

        // MultiPolygon (code 6): components on opposite sides of [4, 6]^2 reject the gap.
        let poly_lo =
            wkb_polygon_2d(&[&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]]);
        let poly_hi = wkb_polygon_2d(&[&[
            (9.0, 9.0),
            (10.0, 9.0),
            (10.0, 10.0),
            (9.0, 10.0),
            (9.0, 9.0),
        ]]);
        let mp_poly = wkb_collection(6, 0, &[poly_lo, poly_hi], true);
        assert!(!wkb_matches_bbox(
            &mp_poly,
            &q_gap,
            GeospatialKind::Geometry
        ));
        assert!(wkb_matches_bbox(&mp_poly, &q_low, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(
            &mp_poly,
            &q_high,
            GeospatialKind::Geometry
        ));

        // Gap-bracketing GeometryCollection (code 7) evaluates members independently.
        let gc_gap = wkb_collection(
            7,
            0,
            &[
                wkb_point(&[0.5, 0.5], 0, true),
                wkb_linestring(&[&[9.0, 9.0], &[10.0, 10.0]], 0, true),
            ],
            true,
        );
        assert!(!wkb_matches_bbox(&gc_gap, &q_gap, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&gc_gap, &q_low, GeospatialKind::Geometry));
        assert!(wkb_matches_bbox(&gc_gap, &q_high, GeospatialKind::Geometry));

        // Partial-NaN contrast:
        // - MULTIPOINT((1, NaN), (NaN, 2)): each point member is XY-empty -> false.
        // - LINESTRING((1, NaN), (NaN, 2)): single component has finite X=[1,1], Y=[2,2] -> true on [1,1]x[2,2].
        let partial_mp = wkb_collection(
            4,
            0,
            &[
                wkb_point(&[1.0, f64::NAN], 0, true),
                wkb_point(&[f64::NAN, 2.0], 0, true),
            ],
            true,
        );
        assert!(!wkb_matches_bbox(
            &partial_mp,
            &BoundingBox::new(0.0, 5.0, 0.0, 5.0),
            GeospatialKind::Geometry,
        ));

        let partial_line = wkb_linestring(&[&[1.0, f64::NAN], &[f64::NAN, 2.0]], 0, true);
        assert!(wkb_matches_bbox(
            &partial_line,
            &BoundingBox::new(1.0, 1.0, 2.0, 2.0),
            GeospatialKind::Geometry,
        ));
        assert!(wkb_matches_bbox(
            &partial_line,
            &BoundingBox::new(0.0, 5.0, 0.0, 5.0),
            GeospatialKind::Geometry,
        ));
        assert!(!wkb_matches_bbox(
            &partial_line,
            &BoundingBox::new(1.0, 1.0, 0.0, 0.0),
            GeospatialKind::Geometry,
        ));

        // GEOGRAPHY MULTIPOINT((170, 0), (-170, 0)): exact component-wise rejection at antimeridian gap [180, 180].
        let antimeridian_mp = wkb_collection(
            4,
            0,
            &[
                wkb_point(&[170.0, 0.0], 0, true),
                wkb_point(&[-170.0, 0.0], 0, true),
            ],
            true,
        );
        assert!(!wkb_matches_bbox(
            &antimeridian_mp,
            &BoundingBox::new(180.0, 180.0, 0.0, 0.0),
            GeospatialKind::Geography,
        ));
        assert!(wkb_matches_bbox(
            &antimeridian_mp,
            &BoundingBox::new(169.0, 171.0, -1.0, 1.0),
            GeospatialKind::Geography,
        ));
        assert!(wkb_matches_bbox(
            &antimeridian_mp,
            &BoundingBox::new(-171.0, -169.0, -1.0, 1.0),
            GeospatialKind::Geography,
        ));
    }
}
