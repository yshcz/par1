//! Column-chunk geospatial statistics ([`GeospatialStatistics`] and
//! [`BoundingBox`]) for Parquet `GEOMETRY` and `GEOGRAPHY` columns.
//!
//! These types model the Thrift `GeospatialStatistics` (field 17 of
//! `ColumnMetaData`) and `BoundingBox` structs directly without enforcing
//! writer-side domain constraints on wire decode (for example, `xmin > xmax`
//! antimeridian wraparound, `-0.0`, `NaN`, or `±Inf` values survive
//! round-tripping verbatim).
//!
//! Two representation invariants are enforced:
//! - Optional `Z` and `M` bounds on [`BoundingBox`] are stored as atomic
//!   `(min, max)` pairs, so half-pairs cannot be constructed.
//! - An empty `geospatial_types` list is normalized to `None` on
//!   [`GeospatialStatistics`], matching the Parquet specification where an
//!   empty or absent list means the set of geometry types is unknown.

use std::hash::{Hash, Hasher};

/// Spatial bounding box for a `GEOMETRY` or `GEOGRAPHY` column chunk
/// (Thrift `BoundingBox`).
///
/// `X` and `Y` bounds are always present; `Z` (elevation) and `M` (measure)
/// bounds are optional `(min, max)` pairs.
///
/// For `X` only, `xmin > xmax` is valid and represents an antimeridian
/// wraparound box matching coordinates with `x >= xmin || x <= xmax`.
///
/// Equality ([`PartialEq`], [`Eq`]) and [`Hash`] compare each coordinate by
/// its IEEE 754 bit pattern ([`f64::to_bits`]), so `-0.0` vs `+0.0` and `NaN`
/// payloads round-trip losslessly and `Eq` holds for every value.
#[derive(Clone, Copy, Debug)]
pub struct BoundingBox {
    x: (f64, f64),
    y: (f64, f64),
    z: Option<(f64, f64)>,
    m: Option<(f64, f64)>,
}

impl BoundingBox {
    /// Creates a 2D bounding box with `X` and `Y` bounds and no `Z` or `M`
    /// ranges.
    #[inline]
    pub const fn new(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Self {
        Self {
            x: (xmin, xmax),
            y: (ymin, ymax),
            z: None,
            m: None,
        }
    }

    /// Returns this bounding box with its `X` range replaced.
    #[inline]
    pub const fn with_x_range(mut self, xmin: f64, xmax: f64) -> Self {
        self.x = (xmin, xmax);
        self
    }

    /// Returns this bounding box with its `Y` range replaced.
    #[inline]
    pub const fn with_y_range(mut self, ymin: f64, ymax: f64) -> Self {
        self.y = (ymin, ymax);
        self
    }

    /// Returns this bounding box with its `Z` range set to `(zmin, zmax)`.
    #[inline]
    pub const fn with_z_range(mut self, zmin: f64, zmax: f64) -> Self {
        self.z = Some((zmin, zmax));
        self
    }

    /// Returns this bounding box with its `M` range set to `(mmin, mmax)`.
    #[inline]
    pub const fn with_m_range(mut self, mmin: f64, mmax: f64) -> Self {
        self.m = Some((mmin, mmax));
        self
    }

    /// Minimum `X` coordinate (easting or westernmost longitude).
    #[inline]
    pub const fn xmin(&self) -> f64 {
        self.x.0
    }

    /// Maximum `X` coordinate (easting or easternmost longitude).
    #[inline]
    pub const fn xmax(&self) -> f64 {
        self.x.1
    }

    /// Minimum `Y` coordinate (northing or southernmost latitude).
    #[inline]
    pub const fn ymin(&self) -> f64 {
        self.y.0
    }

    /// Maximum `Y` coordinate (northing or northernmost latitude).
    #[inline]
    pub const fn ymax(&self) -> f64 {
        self.y.1
    }

    /// Minimum `Z` coordinate, if present.
    #[inline]
    pub const fn zmin(&self) -> Option<f64> {
        match self.z {
            Some((min, _)) => Some(min),
            None => None,
        }
    }

    /// Maximum `Z` coordinate, if present.
    #[inline]
    pub const fn zmax(&self) -> Option<f64> {
        match self.z {
            Some((_, max)) => Some(max),
            None => None,
        }
    }

    /// Minimum `M` coordinate, if present.
    #[inline]
    pub const fn mmin(&self) -> Option<f64> {
        match self.m {
            Some((min, _)) => Some(min),
            None => None,
        }
    }

    /// Maximum `M` coordinate, if present.
    #[inline]
    pub const fn mmax(&self) -> Option<f64> {
        match self.m {
            Some((_, max)) => Some(max),
            None => None,
        }
    }

    /// The `(xmin, xmax)` range.
    #[inline]
    pub const fn x_range(&self) -> (f64, f64) {
        self.x
    }

    /// The `(ymin, ymax)` range.
    #[inline]
    pub const fn y_range(&self) -> (f64, f64) {
        self.y
    }

    /// The `(zmin, zmax)` range, if present.
    #[inline]
    pub const fn z_range(&self) -> Option<(f64, f64)> {
        self.z
    }

    /// The `(mmin, mmax)` range, if present.
    #[inline]
    pub const fn m_range(&self) -> Option<(f64, f64)> {
        self.m
    }

    /// Sets the `X` range to `(xmin, xmax)`.
    #[inline]
    pub fn set_x_range(&mut self, xmin: f64, xmax: f64) {
        self.x = (xmin, xmax);
    }

    /// Sets the `Y` range to `(ymin, ymax)`.
    #[inline]
    pub fn set_y_range(&mut self, ymin: f64, ymax: f64) {
        self.y = (ymin, ymax);
    }

    /// Sets or clears the `Z` range.
    #[inline]
    pub fn set_z_range(&mut self, range: Option<(f64, f64)>) {
        self.z = range;
    }

    /// Sets or clears the `M` range.
    #[inline]
    pub fn set_m_range(&mut self, range: Option<(f64, f64)>) {
        self.m = range;
    }
}

#[inline]
fn pair_bits(pair: (f64, f64)) -> (u64, u64) {
    (pair.0.to_bits(), pair.1.to_bits())
}

#[inline]
fn opt_pair_bits(pair: Option<(f64, f64)>) -> Option<(u64, u64)> {
    pair.map(pair_bits)
}

impl PartialEq for BoundingBox {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        pair_bits(self.x) == pair_bits(other.x)
            && pair_bits(self.y) == pair_bits(other.y)
            && opt_pair_bits(self.z) == opt_pair_bits(other.z)
            && opt_pair_bits(self.m) == opt_pair_bits(other.m)
    }
}

impl Eq for BoundingBox {}

impl Hash for BoundingBox {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        pair_bits(self.x).hash(state);
        pair_bits(self.y).hash(state);
        opt_pair_bits(self.z).hash(state);
        opt_pair_bits(self.m).hash(state);
    }
}

/// Geospatial statistics for a column chunk (Thrift `GeospatialStatistics`,
/// field 17 of `ColumnMetaData`).
///
/// An empty `geospatial_types` list is normalized to `None` so every `Some`
/// slice is guaranteed non-empty.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct GeospatialStatistics {
    bbox: Option<BoundingBox>,
    geospatial_types: Option<Vec<i32>>,
}

#[inline]
fn normalize_types(types: Option<Vec<i32>>) -> Option<Vec<i32>> {
    types.filter(|v| !v.is_empty())
}

impl GeospatialStatistics {
    /// Creates geospatial statistics with optional bounding box and ISO WKB
    /// geometry type codes. An empty `geospatial_types` vector is normalized
    /// to `None`.
    #[inline]
    pub fn new(bbox: Option<BoundingBox>, geospatial_types: Option<Vec<i32>>) -> Self {
        Self {
            bbox,
            geospatial_types: normalize_types(geospatial_types),
        }
    }

    /// Optional spatial bounding box of the column chunk.
    #[inline]
    pub const fn bbox(&self) -> Option<&BoundingBox> {
        self.bbox.as_ref()
    }

    /// Optional non-empty list of ISO WKB geometry type codes observed in the
    /// column chunk (`None` when unknown).
    #[inline]
    pub fn geospatial_types(&self) -> Option<&[i32]> {
        self.geospatial_types.as_deref()
    }

    /// Sets or clears the bounding box.
    #[inline]
    pub fn set_bbox(&mut self, bbox: Option<BoundingBox>) {
        self.bbox = bbox;
    }

    /// Returns these statistics with `bbox` set.
    #[inline]
    pub fn with_bbox(mut self, bbox: Option<BoundingBox>) -> Self {
        self.bbox = bbox;
        self
    }

    /// Sets or clears the geometry type codes, normalizing an empty vector to
    /// `None`.
    #[inline]
    pub fn set_geospatial_types(&mut self, geospatial_types: Option<Vec<i32>>) {
        self.geospatial_types = normalize_types(geospatial_types);
    }

    /// Returns these statistics with `geospatial_types` set, normalizing an
    /// empty vector to `None`.
    #[inline]
    pub fn with_geospatial_types(mut self, geospatial_types: Option<Vec<i32>>) -> Self {
        self.geospatial_types = normalize_types(geospatial_types);
        self
    }

    /// Whether both `bbox` and `geospatial_types` are absent.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.bbox.is_none() && self.geospatial_types.is_none()
    }

    /// Approximate heap bytes owned by these statistics, excluding
    /// `size_of::<Self>()`.
    #[inline]
    pub fn heap_size(&self) -> usize {
        self.geospatial_types
            .as_deref()
            .map_or(0, std::mem::size_of_val)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;

    use super::*;

    fn hash_of<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    #[test]
    fn bounding_box_accessors_and_builders() {
        let mut b = BoundingBox::new(-10.0, 20.0, -30.0, 40.0);
        assert_eq!(b.xmin(), -10.0);
        assert_eq!(b.xmax(), 20.0);
        assert_eq!(b.ymin(), -30.0);
        assert_eq!(b.ymax(), 40.0);
        assert_eq!(b.x_range(), (-10.0, 20.0));
        assert_eq!(b.y_range(), (-30.0, 40.0));
        assert_eq!((b.zmin(), b.zmax(), b.z_range()), (None, None, None));
        assert_eq!((b.mmin(), b.mmax(), b.m_range()), (None, None, None));

        let b_zm = b
            .with_x_range(170.0, -170.0)
            .with_y_range(-5.0, 5.0)
            .with_z_range(1.5, 99.5)
            .with_m_range(0.0, 1000.0);
        assert_eq!(b_zm.x_range(), (170.0, -170.0));
        assert_eq!(b_zm.y_range(), (-5.0, 5.0));
        assert_eq!(b_zm.zmin(), Some(1.5));
        assert_eq!(b_zm.zmax(), Some(99.5));
        assert_eq!(b_zm.mmin(), Some(0.0));
        assert_eq!(b_zm.mmax(), Some(1000.0));

        b.set_x_range(1.0, 2.0);
        b.set_y_range(3.0, 4.0);
        b.set_z_range(Some((5.0, 6.0)));
        b.set_m_range(Some((7.0, 8.0)));
        assert_eq!(b.z_range(), Some((5.0, 6.0)));
        assert_eq!(b.m_range(), Some((7.0, 8.0)));
        b.set_z_range(None);
        b.set_m_range(None);
        assert_eq!((b.z_range(), b.m_range()), (None, None));
    }

    #[test]
    fn bounding_box_bit_exact_equality_and_hash() {
        let pos_zero = BoundingBox::new(0.0, 1.0, 0.0, 1.0);
        let neg_zero = BoundingBox::new(-0.0, 1.0, 0.0, 1.0);
        assert_ne!(pos_zero, neg_zero);

        let nan_a = BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0);
        let nan_b = BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0);
        assert_eq!(nan_a, nan_b);
        assert_eq!(hash_of(&nan_a), hash_of(&nan_b));

        let quiet_payload = f64::from_bits(0x7ff8_0000_0000_0042);
        let nan_payload = BoundingBox::new(quiet_payload, 1.0, 0.0, 1.0);
        assert_ne!(nan_a, nan_payload);
        assert_eq!(nan_payload, nan_payload);
        assert_eq!(hash_of(&nan_payload), hash_of(&nan_payload));
    }

    #[test]
    fn geospatial_statistics_normalizes_empty_types_and_tracks_heap_size() {
        let empty = GeospatialStatistics::new(None, Some(Vec::new()));
        assert!(empty.is_empty());
        assert_eq!(empty.bbox(), None);
        assert_eq!(empty.geospatial_types(), None);
        assert_eq!(empty.heap_size(), 0);
        assert_eq!(empty, GeospatialStatistics::default());

        let bbox = BoundingBox::new(0.0, 1.0, 2.0, 3.0);
        let mut stats = GeospatialStatistics::default()
            .with_bbox(Some(bbox))
            .with_geospatial_types(Some(vec![1, 1001, 2002]));
        assert!(!stats.is_empty());
        assert_eq!(stats.bbox(), Some(&bbox));
        assert_eq!(stats.geospatial_types(), Some(&[1, 1001, 2002][..]));
        assert_eq!(stats.heap_size(), 3 * size_of::<i32>());

        stats.set_geospatial_types(Some(Vec::new()));
        assert_eq!(stats.geospatial_types(), None);
        assert_eq!(stats.heap_size(), 0);

        stats.set_bbox(None);
        assert!(stats.is_empty());
    }
}
