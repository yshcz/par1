//! Pure-Rust ISO WKB parser and [`WkbGeometryBounder`] for Parquet
//! `GeospatialStatistics`.

use par1_format::geospatial::{BoundingBox, GeospatialStatistics};

/// Maximum nesting depth permitted for recursive WKB containers
/// (`MultiPoint`, `MultiLineString`, `MultiPolygon`, `GeometryCollection`).
///
/// The top-level geometry sits at depth `0`; child geometries beyond depth
/// `MAX_WKB_DEPTH` are rejected as malformed to prevent stack overflow on
/// hostile inputs.
pub const MAX_WKB_DEPTH: usize = 128;

/// Internal ISO WKB parse error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WkbError {
    UnexpectedEof,
    InvalidByteOrder,
    InvalidTypeCode,
    UnexpectedChildType,
    InconsistentDims,
    MaxDepthExceeded,
}

/// ISO WKB coordinate dimension layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WkbDimensions {
    Xy = 0,
    Xyz = 1,
    Xym = 2,
    Xyzm = 3,
}

impl WkbDimensions {
    #[inline]
    pub(crate) const fn stride_bytes(self) -> usize {
        match self {
            Self::Xy => 16,
            Self::Xyz | Self::Xym => 24,
            Self::Xyzm => 32,
        }
    }
}

/// ISO WKB base geometry type (`1..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WkbGeometryType {
    Point = 1,
    LineString = 2,
    Polygon = 3,
    MultiPoint = 4,
    MultiLineString = 5,
    MultiPolygon = 6,
    GeometryCollection = 7,
}

impl WkbGeometryType {
    /// Expected child base type for `Multi*` collections, or `None` for
    /// `GeometryCollection`.
    #[inline]
    pub(crate) const fn expected_child_type(self) -> Option<Self> {
        match self {
            Self::MultiPoint => Some(Self::Point),
            Self::MultiLineString => Some(Self::LineString),
            Self::MultiPolygon => Some(Self::Polygon),
            Self::GeometryCollection | Self::Point | Self::LineString | Self::Polygon => None,
        }
    }
}

/// Decoded ISO WKB geometry header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WkbHeader {
    pub(crate) little_endian: bool,
    pub(crate) geometry_type: WkbGeometryType,
    pub(crate) dimensions: WkbDimensions,
}

impl WkbHeader {
    /// Bit index in `0..28` ordered identically to ascending ISO WKB codes
    /// (`1..=7`, `1001..=1007`, `2001..=2007`, `3001..=3007`).
    #[inline]
    const fn type_bit(self) -> u32 {
        let dim = self.dimensions as u32;
        let base = self.geometry_type as u32 - 1;
        1_u32 << (dim * 7 + base)
    }
}

/// Explicit 3-state accumulator for a single coordinate axis.
///
/// Tracks empty, finite `[min, max]`, and non-finite (`±Inf`) states explicitly
/// without relying on `isinf(min - max)` sentinels, avoiding overflow bugs on
/// huge finite spans (e.g. `[-1e308, 1e308]`) and `Inf - Inf = NaN` leaks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum AxisRange {
    #[default]
    Empty,
    Finite {
        min: f64,
        max: f64,
    },
    NonFinite,
}

impl AxisRange {
    /// Updates this axis with a single scalar ordinate.
    ///
    /// - `NaN` is skipped per scalar (Parquet `Geospatial.md`).
    /// - `±Inf` transitions this axis to [`Self::NonFinite`] so it is never
    ///   silently dropped and never written as `±Inf` to Thrift.
    /// - `-0.0` is canonicalized to `+0.0` for order-independent determinism.
    #[inline]
    pub(crate) fn update(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        if !value.is_finite() {
            *self = Self::NonFinite;
            return;
        }
        let value = if value == 0.0 { 0.0 } else { value };
        match self {
            Self::Empty => {
                *self = Self::Finite {
                    min: value,
                    max: value,
                };
            }
            Self::Finite { min, max } => {
                if value < *min {
                    *min = value;
                }
                if value > *max {
                    *max = value;
                }
            }
            Self::NonFinite => {}
        }
    }

    /// Merges another axis accumulator into `self`.
    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        match (*self, other) {
            (Self::NonFinite, _) | (_, Self::Empty) => {}
            (_, Self::NonFinite) => *self = Self::NonFinite,
            (Self::Empty, Self::Finite { min, max }) => {
                *self = Self::Finite { min, max };
            }
            (
                Self::Finite {
                    min: a_min,
                    max: a_max,
                },
                Self::Finite {
                    min: b_min,
                    max: b_max,
                },
            ) => {
                *self = Self::Finite {
                    min: if b_min < a_min { b_min } else { a_min },
                    max: if b_max > a_max { b_max } else { a_max },
                };
            }
        }
    }

    #[inline]
    pub(crate) const fn as_finite(self) -> Option<(f64, f64)> {
        match self {
            Self::Finite { min, max } => Some((min, max)),
            Self::Empty | Self::NonFinite => None,
        }
    }
}

/// Four-axis coordinate accumulator (`X`, `Y`, `Z`, `M`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CoordinateBounds {
    pub(crate) x: AxisRange,
    pub(crate) y: AxisRange,
    pub(crate) z: AxisRange,
    pub(crate) m: AxisRange,
}

impl CoordinateBounds {
    #[inline]
    pub(crate) const fn is_xy_empty(self) -> bool {
        matches!(self.x, AxisRange::Empty) || matches!(self.y, AxisRange::Empty)
    }

    #[inline]
    pub(crate) const fn has_non_finite_xy(self) -> bool {
        matches!(self.x, AxisRange::NonFinite) || matches!(self.y, AxisRange::NonFinite)
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.x.merge(other.x);
        self.y.merge(other.y);
        self.z.merge(other.z);
        self.m.merge(other.m);
    }

    #[inline]
    pub(crate) fn to_bounding_box(self) -> Option<BoundingBox> {
        let (xmin, xmax) = self.x.as_finite()?;
        let (ymin, ymax) = self.y.as_finite()?;
        let mut bbox = BoundingBox::new(xmin, xmax, ymin, ymax);
        if let Some((zmin, zmax)) = self.z.as_finite() {
            bbox = bbox.with_z_range(zmin, zmax);
        }
        if let Some((mmin, mmax)) = self.m.as_finite() {
            bbox = bbox.with_m_range(mmin, mmax);
        }
        Some(bbox)
    }
}

/// Zero-copy, overflow-checked ISO WKB byte cursor.
pub(crate) struct WkbReader<'a> {
    bytes: &'a [u8],
}

impl<'a> WkbReader<'a> {
    #[inline]
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, WkbError> {
        let (&first, rest) = self.bytes.split_first().ok_or(WkbError::UnexpectedEof)?;
        self.bytes = rest;
        Ok(first)
    }

    #[inline]
    pub(crate) fn read_u32(&mut self, little_endian: bool) -> Result<u32, WkbError> {
        let (head, rest) = self
            .bytes
            .split_at_checked(4)
            .ok_or(WkbError::UnexpectedEof)?;
        self.bytes = rest;
        let arr = [head[0], head[1], head[2], head[3]];
        Ok(if little_endian {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        })
    }

    /// Ensures `count * min_item_bytes <= self.bytes.len()` using 64-bit
    /// checked arithmetic so huge counts fail in O(1) without overflow on
    /// 32-bit or 64-bit targets.
    #[inline]
    pub(crate) fn check_min_bytes(&self, count: u32, min_item_bytes: u64) -> Result<(), WkbError> {
        let needed = u64::from(count)
            .checked_mul(min_item_bytes)
            .ok_or(WkbError::UnexpectedEof)?;
        if needed > self.bytes.len() as u64 {
            return Err(WkbError::UnexpectedEof);
        }
        Ok(())
    }

    /// Decodes a 5-byte ISO WKB header (1-byte endian flag + 4-byte ISO type
    /// code), rejecting invalid byte-order flags (`>= 0x02`), EWKB flags, and
    /// non-ISO/unsupported type codes.
    #[inline]
    pub(crate) fn read_header(&mut self) -> Result<WkbHeader, WkbError> {
        let little_endian = match self.read_u8()? {
            0x00 => false,
            0x01 => true,
            _ => return Err(WkbError::InvalidByteOrder),
        };
        let code = self.read_u32(little_endian)?;
        let base = code % 1000;
        let dim = code / 1000;
        let geometry_type = match base {
            1 => WkbGeometryType::Point,
            2 => WkbGeometryType::LineString,
            3 => WkbGeometryType::Polygon,
            4 => WkbGeometryType::MultiPoint,
            5 => WkbGeometryType::MultiLineString,
            6 => WkbGeometryType::MultiPolygon,
            7 => WkbGeometryType::GeometryCollection,
            _ => return Err(WkbError::InvalidTypeCode),
        };
        let dimensions = match dim {
            0 => WkbDimensions::Xy,
            1 => WkbDimensions::Xyz,
            2 => WkbDimensions::Xym,
            3 => WkbDimensions::Xyzm,
            _ => return Err(WkbError::InvalidTypeCode),
        };
        Ok(WkbHeader {
            little_endian,
            geometry_type,
            dimensions,
        })
    }

    /// Reads `n_coords` coordinates of layout `dimensions` and updates `bounds`.
    pub(crate) fn read_coords_into(
        &mut self,
        n_coords: u32,
        dimensions: WkbDimensions,
        little_endian: bool,
        bounds: &mut CoordinateBounds,
    ) -> Result<(), WkbError> {
        let stride = dimensions.stride_bytes();
        let total_u64 = u64::from(n_coords)
            .checked_mul(stride as u64)
            .ok_or(WkbError::UnexpectedEof)?;
        if total_u64 > self.bytes.len() as u64 {
            return Err(WkbError::UnexpectedEof);
        }
        let (coord_bytes, rest) = self.bytes.split_at(total_u64 as usize);
        self.bytes = rest;

        match dimensions {
            WkbDimensions::Xy => {
                for chunk in coord_bytes.as_chunks::<16>().0 {
                    bounds.x.update(decode_f64(&chunk[0..8], little_endian));
                    bounds.y.update(decode_f64(&chunk[8..16], little_endian));
                }
            }
            WkbDimensions::Xyz => {
                for chunk in coord_bytes.as_chunks::<24>().0 {
                    bounds.x.update(decode_f64(&chunk[0..8], little_endian));
                    bounds.y.update(decode_f64(&chunk[8..16], little_endian));
                    bounds.z.update(decode_f64(&chunk[16..24], little_endian));
                }
            }
            WkbDimensions::Xym => {
                for chunk in coord_bytes.as_chunks::<24>().0 {
                    bounds.x.update(decode_f64(&chunk[0..8], little_endian));
                    bounds.y.update(decode_f64(&chunk[8..16], little_endian));
                    bounds.m.update(decode_f64(&chunk[16..24], little_endian));
                }
            }
            WkbDimensions::Xyzm => {
                for chunk in coord_bytes.as_chunks::<32>().0 {
                    bounds.x.update(decode_f64(&chunk[0..8], little_endian));
                    bounds.y.update(decode_f64(&chunk[8..16], little_endian));
                    bounds.z.update(decode_f64(&chunk[16..24], little_endian));
                    bounds.m.update(decode_f64(&chunk[24..32], little_endian));
                }
            }
        }
        Ok(())
    }

    /// Reads a polygon's ring count and all ring vertex sequences into `bounds`.
    pub(crate) fn read_polygon_into(
        &mut self,
        dimensions: WkbDimensions,
        little_endian: bool,
        bounds: &mut CoordinateBounds,
    ) -> Result<(), WkbError> {
        let num_rings = self.read_u32(little_endian)?;
        // Every ring starts with a 4-byte point count.
        self.check_min_bytes(num_rings, 4)?;
        for _ in 0..num_rings {
            let num_points = self.read_u32(little_endian)?;
            self.read_coords_into(num_points, dimensions, little_endian, bounds)?;
        }
        Ok(())
    }
}

#[inline]
fn decode_f64(bytes: &[u8], little_endian: bool) -> f64 {
    let arr = [
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ];
    if little_endian {
        f64::from_le_bytes(arr)
    } else {
        f64::from_be_bytes(arr)
    }
}

/// Pure-Rust ISO WKB accumulator that computes Parquet column-chunk
/// [`GeospatialStatistics`] (`bbox` and top-level `geospatial_types`) for
/// planar `GEOMETRY` columns.
///
/// # Semantics
///
/// - Accepts little-endian (`0x01`) and big-endian (`0x00`) ISO WKB, including
///   mixed endianness across nested child geometries.
/// - Validates exact ISO WKB type codes (`1..=7`, `1001..=1007`, `2001..=2007`,
///   `3001..=3007`), enforces child base types inside `MultiPoint`,
///   `MultiLineString`, and `MultiPolygon`, and requires every child of a
///   `Multi*` container or `GeometryCollection` to match its parent's
///   coordinate dimensions (`XY`, `XYZ`, `XYM`, or `XYZM`).
/// - Records top-level geometry type codes only (including empty non-null
///   geometries such as `POINT (NaN NaN)` or `LINESTRING EMPTY`), returned
///   deduplicated and sorted ascending.
/// - Skips `NaN` ordinates per scalar; omits the entire `bbox` if `X` or `Y`
///   has no finite coordinate or observes `±Inf`, and omits `Z` or `M` if that
///   axis has no finite coordinate or observes `±Inf`.
/// - Any malformed WKB input poisons the bounder for the rest of the chunk so
///   [`Self::finish`] returns `None` and resets state for the next chunk.
#[derive(Clone, Debug)]
pub struct WkbGeometryBounder {
    bounds: CoordinateBounds,
    types_mask: u32,
    valid: bool,
}

impl Default for WkbGeometryBounder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WkbGeometryBounder {
    /// Creates an empty, valid bounder.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bounds: CoordinateBounds {
                x: AxisRange::Empty,
                y: AxisRange::Empty,
                z: AxisRange::Empty,
                m: AxisRange::Empty,
            },
            types_mask: 0,
            valid: true,
        }
    }

    /// Returns `true` if no malformed WKB has been encountered since creation
    /// or the last [`Self::finish`] / [`Self::reset`].
    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Feeds one non-null WKB geometry into the accumulator.
    ///
    /// Once invalidated by malformed WKB, subsequent calls are no-ops until
    /// [`Self::finish`] or [`Self::reset`].
    pub fn update_wkb(&mut self, wkb: &[u8]) {
        if !self.valid {
            return;
        }
        let mut reader = WkbReader::new(wkb);
        let parsed = parse_for_bound(
            &mut reader,
            0,
            None,
            None,
            true,
            &mut self.bounds,
            &mut self.types_mask,
        );
        if parsed.is_err() || !reader.is_empty() {
            self.valid = false;
        }
    }

    /// Merges another bounder's accumulated state into `self`.
    ///
    /// If either bounder is invalid, `self` becomes invalid.
    pub fn merge(&mut self, other: &Self) {
        if !self.valid {
            return;
        }
        if !other.valid {
            self.valid = false;
            return;
        }
        self.bounds.merge(other.bounds);
        self.types_mask |= other.types_mask;
    }

    /// Resets the bounder to its initial empty, valid state.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Finalizes the accumulated [`GeospatialStatistics`] and resets the
    /// bounder for reuse on the next column chunk.
    ///
    /// Returns `None` if the bounder was poisoned by malformed WKB or if no
    /// non-null geometries were observed (all-null or zero-row chunk).
    #[must_use]
    pub fn finish(&mut self) -> Option<GeospatialStatistics> {
        let result = if !self.valid {
            None
        } else {
            let bbox = self.bounds.to_bounding_box();
            let types = decode_types_mask(self.types_mask);
            if bbox.is_none() && types.is_none() {
                None
            } else {
                Some(GeospatialStatistics::new(bbox, types))
            }
        };
        self.reset();
        result
    }
}

fn decode_types_mask(mut mask: u32) -> Option<Vec<i32>> {
    if mask == 0 {
        return None;
    }
    let mut types = Vec::with_capacity(mask.count_ones() as usize);
    while mask != 0 {
        let bit = mask.trailing_zeros();
        let dim = (bit / 7) as i32;
        let base = (bit % 7) as i32 + 1;
        types.push(dim * 1000 + base);
        mask &= mask - 1;
    }
    Some(types)
}

fn parse_for_bound(
    reader: &mut WkbReader<'_>,
    depth: usize,
    expected_base: Option<WkbGeometryType>,
    expected_dims: Option<WkbDimensions>,
    record_type: bool,
    bounds: &mut CoordinateBounds,
    types_mask: &mut u32,
) -> Result<(), WkbError> {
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
    if record_type {
        *types_mask |= header.type_bit();
    }
    match header.geometry_type {
        WkbGeometryType::Point => {
            reader.read_coords_into(1, header.dimensions, header.little_endian, bounds)?;
        }
        WkbGeometryType::LineString => {
            let n_coords = reader.read_u32(header.little_endian)?;
            reader.read_coords_into(n_coords, header.dimensions, header.little_endian, bounds)?;
        }
        WkbGeometryType::Polygon => {
            reader.read_polygon_into(header.dimensions, header.little_endian, bounds)?;
        }
        WkbGeometryType::MultiPoint
        | WkbGeometryType::MultiLineString
        | WkbGeometryType::MultiPolygon
        | WkbGeometryType::GeometryCollection => {
            let num_parts = reader.read_u32(header.little_endian)?;
            // Each child geometry requires at least a 5-byte header.
            reader.check_min_bytes(num_parts, 5)?;
            let child_expected = header.geometry_type.expected_child_type();
            for _ in 0..num_parts {
                parse_for_bound(
                    reader,
                    depth + 1,
                    child_expected,
                    Some(header.dimensions),
                    false,
                    bounds,
                    types_mask,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod test_helpers {
    pub(crate) fn push_u32(buf: &mut Vec<u8>, v: u32, le: bool) {
        if le {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    }

    pub(crate) fn push_f64(buf: &mut Vec<u8>, v: f64, le: bool) {
        if le {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    }

    pub(crate) fn wkb_point(coords: &[f64], dim_offset: u32, le: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, dim_offset + 1, le);
        for &c in coords {
            push_f64(&mut out, c, le);
        }
        out
    }

    pub(crate) fn wkb_linestring(coords: &[&[f64]], dim_offset: u32, le: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, dim_offset + 2, le);
        push_u32(&mut out, coords.len() as u32, le);
        for pt in coords {
            for &c in *pt {
                push_f64(&mut out, c, le);
            }
        }
        out
    }

    pub(crate) fn wkb_polygon(rings: &[&[&[f64]]], dim_offset: u32, le: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, dim_offset + 3, le);
        push_u32(&mut out, rings.len() as u32, le);
        for ring in rings {
            push_u32(&mut out, ring.len() as u32, le);
            for pt in *ring {
                for &c in *pt {
                    push_f64(&mut out, c, le);
                }
            }
        }
        out
    }

    pub(crate) fn wkb_collection(
        base_code: u32,
        dim_offset: u32,
        parts: &[Vec<u8>],
        le: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(u8::from(le));
        push_u32(&mut out, dim_offset + base_code, le);
        push_u32(&mut out, parts.len() as u32, le);
        for part in parts {
            out.extend_from_slice(part);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::*;
    use super::*;

    #[test]
    fn all_28_iso_codes_empty_and_non_empty() {
        let mut empty_bounder = WkbGeometryBounder::new();
        let mut non_empty_bounder = WkbGeometryBounder::new();
        let mut expected_codes = Vec::new();

        for (dim_idx, dim_offset) in [0_u32, 1000, 2000, 3000].into_iter().enumerate() {
            let n_ords = match dim_idx {
                0 => 2,
                1 | 2 => 3,
                3 => 4,
                _ => unreachable!(),
            };
            let nan_pt = vec![f64::NAN; n_ords];
            let sample_pt: Vec<f64> = (0..n_ords).map(|i| (dim_idx * 10 + i + 1) as f64).collect();

            for base in 1_u32..=7 {
                expected_codes.push((dim_offset + base) as i32);
                let le = (base + dim_idx as u32).is_multiple_of(2);
                let empty_wkb = match base {
                    1 => wkb_point(&nan_pt, dim_offset, le),
                    2 => wkb_linestring(&[], dim_offset, le),
                    3 => wkb_polygon(&[], dim_offset, le),
                    4..=7 => wkb_collection(base, dim_offset, &[], le),
                    _ => unreachable!(),
                };
                empty_bounder.update_wkb(&empty_wkb);
                assert!(empty_bounder.is_valid(), "empty code {}", dim_offset + base);

                let non_empty_wkb = match base {
                    1 => wkb_point(&sample_pt, dim_offset, le),
                    2 => wkb_linestring(&[&sample_pt], dim_offset, le),
                    3 => wkb_polygon(&[&[&sample_pt]], dim_offset, le),
                    4 => {
                        wkb_collection(4, dim_offset, &[wkb_point(&sample_pt, dim_offset, !le)], le)
                    }
                    5 => wkb_collection(
                        5,
                        dim_offset,
                        &[wkb_linestring(&[&sample_pt], dim_offset, !le)],
                        le,
                    ),
                    6 => wkb_collection(
                        6,
                        dim_offset,
                        &[wkb_polygon(&[&[&sample_pt]], dim_offset, !le)],
                        le,
                    ),
                    7 => wkb_collection(
                        7,
                        dim_offset,
                        &[
                            wkb_point(&sample_pt, dim_offset, !le),
                            wkb_linestring(&[&sample_pt], dim_offset, le),
                        ],
                        le,
                    ),
                    _ => unreachable!(),
                };
                non_empty_bounder.update_wkb(&non_empty_wkb);
                assert!(
                    non_empty_bounder.is_valid(),
                    "non-empty code {}",
                    dim_offset + base
                );
            }
        }

        let empty_stats = empty_bounder.finish().expect("empty geometries emit types");
        assert_eq!(empty_stats.bbox(), None);
        assert_eq!(
            empty_stats.geospatial_types(),
            Some(expected_codes.as_slice())
        );

        let stats = non_empty_bounder.finish().expect("non-empty stats");
        assert_eq!(stats.geospatial_types(), Some(expected_codes.as_slice()));
        let bbox = stats.bbox().expect("bbox present");
        assert_eq!(bbox.x_range(), (1.0, 31.0));
        assert_eq!(bbox.y_range(), (2.0, 32.0));
        assert_eq!(bbox.z_range(), Some((13.0, 33.0)));
        assert_eq!(bbox.m_range(), Some((23.0, 34.0)));
    }

    #[test]
    fn mixed_endian_parent_and_child_and_top_level_types_only() {
        let p_le = wkb_point(&[10.0, 20.0, 30.0], 1000, true);
        let l_be = wkb_linestring(&[&[-5.0, 40.0, 50.0]], 1000, false);
        let gc = wkb_collection(7, 1000, &[p_le, l_be], false);

        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&gc);
        let stats = b.finish().unwrap();
        // Top-level code only (1007), not child codes 1001 or 1002.
        assert_eq!(stats.geospatial_types(), Some(&[1007][..]));
        assert_eq!(
            stats.bbox(),
            Some(&BoundingBox::new(-5.0, 10.0, 20.0, 40.0).with_z_range(30.0, 50.0))
        );
    }

    #[test]
    fn rejects_heterogeneous_zm_children_in_collections() {
        let cases = [
            // 2D MultiPoint containing Point Z.
            (
                "2d_multipoint_with_point_z",
                wkb_collection(4, 0, &[wkb_point(&[1.0, 2.0, 30.0], 1000, true)], true),
            ),
            // 2D MultiLineString containing LineString M.
            (
                "2d_multilinestring_with_line_m",
                wkb_collection(
                    5,
                    0,
                    &[wkb_linestring(&[&[1.0, 2.0, 3.0]], 2000, true)],
                    true,
                ),
            ),
            // 2D MultiPolygon containing Polygon ZM.
            (
                "2d_multipolygon_with_poly_zm",
                wkb_collection(
                    6,
                    0,
                    &[wkb_polygon(&[&[&[1.0, 2.0, 3.0, 4.0]]], 3000, true)],
                    true,
                ),
            ),
            // 2D GeometryCollection containing Point Z and Point M.
            (
                "2d_gc_with_point_z_and_point_m",
                wkb_collection(
                    7,
                    0,
                    &[
                        wkb_point(&[10.0, 20.0, 30.0], 1000, true),
                        wkb_point(&[-5.0, 40.0, 99.0], 2000, false),
                    ],
                    false,
                ),
            ),
            // XYZ MultiPoint containing 2D Point.
            (
                "xyz_multipoint_with_2d_point",
                wkb_collection(4, 1000, &[wkb_point(&[1.0, 2.0], 0, true)], true),
            ),
            // XYZ GeometryCollection containing nested 2D GeometryCollection.
            (
                "xyz_gc_with_nested_2d_gc",
                wkb_collection(7, 1000, &[wkb_collection(7, 0, &[], true)], true),
            ),
            // Second child mismatches after valid first child.
            (
                "gc_second_child_mismatches",
                wkb_collection(
                    7,
                    1000,
                    &[
                        wkb_point(&[1.0, 2.0, 3.0], 1000, true),
                        wkb_point(&[4.0, 5.0, 6.0], 2000, true),
                    ],
                    true,
                ),
            ),
        ];

        for (label, wkb) in cases {
            let mut b = WkbGeometryBounder::new();
            b.update_wkb(&wkb);
            assert!(!b.is_valid(), "{label}: inconsistent dims must poison");
            assert_eq!(b.finish(), None, "{label}: poisoned bounder returns None");
        }
    }

    #[test]
    fn partial_nan_inf_huge_finite_and_negative_zero() {
        // POINT(1, NaN): X populated, Y empty -> bbox omitted, type recorded.
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&wkb_point(&[1.0, f64::NAN], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), None);
        assert_eq!(stats.geospatial_types(), Some(&[1][..]));

        // POINT(1, NaN) + POINT(NaN, 2) in one chunk -> per-scalar NaN skipping yields X=[1,1], Y=[2,2].
        b.update_wkb(&wkb_point(&[1.0, f64::NAN], 0, true));
        b.update_wkb(&wkb_point(&[f64::NAN, 2.0], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0)));

        // LINESTRING(0 NaN, 0 1, 1 2): NaN skipped per scalar.
        b.update_wkb(&wkb_linestring(
            &[&[0.0, f64::NAN], &[0.0, 1.0], &[1.0, 2.0]],
            0,
            true,
        ));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(0.0, 1.0, 1.0, 2.0)));

        // POINT Z(1, 2, NaN): Z omitted, XY present.
        b.update_wkb(&wkb_point(&[1.0, 2.0, f64::NAN], 1000, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0)));
        assert_eq!(stats.geospatial_types(), Some(&[1001][..]));

        // POINT(+Inf, 10) or LINESTRING(0 0, +Inf 0): X becomes NonFinite -> bbox omitted.
        b.update_wkb(&wkb_linestring(
            &[&[0.0, 0.0], &[f64::INFINITY, 0.0]],
            0,
            true,
        ));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), None);
        assert_eq!(stats.geospatial_types(), Some(&[2][..]));

        // POINT Z(1, 2, -Inf): Z becomes NonFinite -> Z omitted, XY kept.
        b.update_wkb(&wkb_point(&[1.0, 2.0, f64::NEG_INFINITY], 1000, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0)));

        // Huge finite span [-1e308, 1e308] whose difference overflows f64 to Inf:
        // must NOT be falsely treated as empty!
        b.update_wkb(&wkb_linestring(&[&[-1e308, 0.0], &[1e308, 0.0]], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(
            stats.bbox(),
            Some(&BoundingBox::new(-1e308, 1e308, 0.0, 0.0))
        );

        // -0.0 / +0.0 canonicalization: identical bit pattern regardless of order.
        let mut b1 = WkbGeometryBounder::new();
        b1.update_wkb(&wkb_point(&[-0.0, -0.0], 0, true));
        b1.update_wkb(&wkb_point(&[0.0, 0.0], 0, true));
        let mut b2 = WkbGeometryBounder::new();
        b2.update_wkb(&wkb_point(&[0.0, 0.0], 0, true));
        b2.update_wkb(&wkb_point(&[-0.0, -0.0], 0, true));
        let s1 = b1.finish().unwrap();
        let s2 = b2.finish().unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.bbox().unwrap().xmin().to_bits(), 0.0_f64.to_bits());
        assert_eq!(s1.bbox().unwrap().ymin().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn xym_populates_m_not_z_and_mixed_dims_sort_dedup() {
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&wkb_point(&[1.0, 2.0, 50.0], 2000, true)); // XYM
        b.update_wkb(&wkb_point(&[3.0, 4.0], 0, true)); // XY
        b.update_wkb(&wkb_point(&[5.0, 6.0, 10.0], 1000, false)); // XYZ
        b.update_wkb(&wkb_point(&[1.0, 2.0, 60.0], 2000, false)); // duplicate type

        let stats = b.finish().unwrap();
        assert_eq!(stats.geospatial_types(), Some(&[1, 1001, 2001][..]));
        assert_eq!(
            stats.bbox(),
            Some(
                &BoundingBox::new(1.0, 5.0, 2.0, 6.0)
                    .with_z_range(10.0, 10.0)
                    .with_m_range(50.0, 60.0)
            )
        );
    }

    #[test]
    fn empty_polygon_and_empty_rings() {
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&wkb_polygon(&[], 0, true));
        b.update_wkb(&wkb_polygon(&[&[]], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), None);
        assert_eq!(stats.geospatial_types(), Some(&[3][..]));

        // Ring 0 empty, ring 1 non-empty.
        b.update_wkb(&wkb_polygon(&[&[], &[&[2.0, 3.0], &[4.0, 5.0]]], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(2.0, 4.0, 3.0, 5.0)));
    }

    #[test]
    fn all_null_chunk_emits_none_and_poisoning_resets() {
        let mut b = WkbGeometryBounder::new();
        assert!(b.is_valid());
        assert_eq!(b.finish(), None);
        assert!(b.is_valid());

        // Valid followed by corrupt followed by valid -> poisoned -> None.
        b.update_wkb(&wkb_point(&[1.0, 2.0], 0, true));
        b.update_wkb(&[]);
        assert!(!b.is_valid());
        b.update_wkb(&wkb_point(&[3.0, 4.0], 0, true));
        assert!(!b.is_valid());
        assert_eq!(b.finish(), None);

        // Next chunk after finish() starts clean.
        assert!(b.is_valid());
        b.update_wkb(&wkb_point(&[7.0, 8.0], 0, true));
        let stats = b.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(7.0, 7.0, 8.0, 8.0)));
    }

    #[test]
    fn rejects_invalid_byte_order_codes_truncations_trailing_and_overflow() {
        // Invalid byte-order flags.
        for bad_order in [0x02_u8, 0x7f, 0xff] {
            let mut wkb = wkb_point(&[1.0, 2.0], 0, true);
            wkb[0] = bad_order;
            let mut b = WkbGeometryBounder::new();
            b.update_wkb(&wkb);
            assert!(!b.is_valid(), "byte order {bad_order:#x}");
        }

        // Invalid ISO / EWKB / curved / surface type codes (no `& 0x7` bitmasking).
        for bad_code in [
            0_u32,
            8,
            15,
            17,
            1000,
            1008,
            1015, // PolyhedralSurface Z
            1017, // Triangle Z
            2000,
            3000,
            4001,
            0x2000_0001, // EWKB SRID flag
            0x8000_0001, // EWKB Z flag
            0xC000_0001, // EWKB ZM flag
        ] {
            let mut wkb = vec![0x01];
            push_u32(&mut wkb, bad_code, true);
            wkb.extend_from_slice(&[0_u8; 32]);
            let mut b = WkbGeometryBounder::new();
            b.update_wkb(&wkb);
            assert!(!b.is_valid(), "bad code {bad_code:#x}");
        }

        // Every prefix truncation 0..len and trailing extra byte.
        let valid_poly = wkb_polygon(
            &[&[&[0.0, 0.0], &[1.0, 0.0], &[1.0, 1.0], &[0.0, 0.0]]],
            0,
            true,
        );
        for len in 0..valid_poly.len() {
            let mut b = WkbGeometryBounder::new();
            b.update_wkb(&valid_poly[..len]);
            assert!(!b.is_valid(), "prefix len {len}");
        }
        let mut with_trailing = valid_poly;
        with_trailing.push(0x00);
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&with_trailing);
        assert!(!b.is_valid(), "trailing byte");

        // Overflowing counts (32-bit multiplication wrap & u32::MAX) for LineString, Polygon, Collection.
        for bad_count in [0x1000_0001_u32, 0x4000_0001, u32::MAX] {
            for geom_code in [2_u32, 3, 4, 7] {
                let mut wkb = vec![0x01];
                push_u32(&mut wkb, geom_code, true);
                push_u32(&mut wkb, bad_count, true);
                let mut b = WkbGeometryBounder::new();
                b.update_wkb(&wkb);
                assert!(
                    !b.is_valid(),
                    "overflow count {bad_count:#x} code {geom_code}"
                );
            }
        }

        // Wrong child type inside MultiPoint (contains a LineString).
        let bad_mp = wkb_collection(4, 0, &[wkb_linestring(&[&[0.0, 0.0]], 0, true)], true);
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&bad_mp);
        assert!(!b.is_valid(), "MultiPoint with LineString child");
    }

    #[test]
    fn enforces_max_nesting_depth() {
        fn nested_gc(depth: usize) -> Vec<u8> {
            let mut cur = wkb_point(&[1.0, 2.0], 0, true);
            for _ in 0..depth {
                cur = wkb_collection(7, 0, &[cur], true);
            }
            cur
        }

        // Depth == MAX_WKB_DEPTH (leaf at depth 128) succeeds.
        let mut ok = WkbGeometryBounder::new();
        ok.update_wkb(&nested_gc(MAX_WKB_DEPTH));
        assert!(ok.is_valid());
        assert_eq!(
            ok.finish().unwrap().bbox(),
            Some(&BoundingBox::new(1.0, 1.0, 2.0, 2.0))
        );

        // Depth == MAX_WKB_DEPTH + 1 and 200 fail cleanly without stack overflow.
        for too_deep in [MAX_WKB_DEPTH + 1, 200] {
            let mut bad = WkbGeometryBounder::new();
            bad.update_wkb(&nested_gc(too_deep));
            assert!(!bad.is_valid(), "depth {too_deep} should fail");
            assert_eq!(bad.finish(), None);
        }
    }

    #[test]
    fn merge_combines_bounds_and_propagates_invalidity() {
        let mut a = WkbGeometryBounder::new();
        a.update_wkb(&wkb_point(&[1.0, 2.0], 0, true));
        let mut b = WkbGeometryBounder::new();
        b.update_wkb(&wkb_point(&[5.0, -3.0, 9.0], 1000, false));
        a.merge(&b);
        let stats = a.finish().unwrap();
        assert_eq!(stats.geospatial_types(), Some(&[1, 1001][..]));
        assert_eq!(
            stats.bbox(),
            Some(&BoundingBox::new(1.0, 5.0, -3.0, 2.0).with_z_range(9.0, 9.0))
        );

        let mut valid = WkbGeometryBounder::new();
        valid.update_wkb(&wkb_point(&[1.0, 2.0], 0, true));
        let mut invalid = WkbGeometryBounder::new();
        invalid.update_wkb(&[]);
        valid.merge(&invalid);
        assert!(!valid.is_valid());
        assert_eq!(valid.finish(), None);
    }
}
