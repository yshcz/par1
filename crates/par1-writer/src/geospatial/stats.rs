//! Chunk-level geospatial statistics accumulators for `GEOMETRY` and
//! `GEOGRAPHY` columns.

use std::fmt;

use par1_format::geospatial::GeospatialStatistics;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::LogicalType;
use par1_ir::geospatial::WkbGeometryBounder;

/// Per-column-chunk accumulator for Parquet `ColumnMetaData.geospatial_statistics`.
///
/// The writer invokes [`Self::update_wkb`] for non-null WKB values in the
/// active row group's column chunk, [`Self::finish`] when closing the chunk,
/// and [`Self::reset`] when discarding a speculative dictionary or resetting
/// the encoder for the next row group.
///
/// For dictionary-encoded pages, the writer may call [`Self::update_wkb`] once
/// per distinct dictionary entry rather than once per duplicate row, so
/// implementations must be idempotent with respect to duplicate values.
///
/// # Example
///
/// ```
/// use par1_format::types::LogicalType;
/// use par1_writer::geospatial::{
///     BoundingBox, GeoStatsAccumulator, GeospatialStatistics, WkbGeometryBounder,
/// };
/// use par1_writer::WriteOptions;
///
/// #[derive(Debug, Default)]
/// struct ConstantGeographyBounder {
///     seen: bool,
/// }
///
/// impl GeoStatsAccumulator for ConstantGeographyBounder {
///     fn update_wkb(&mut self, _wkb: &[u8]) {
///         self.seen = true;
///     }
///
///     fn reset(&mut self) {
///         self.seen = false;
///     }
///
///     fn finish(&mut self) -> Option<GeospatialStatistics> {
///         let seen = std::mem::replace(&mut self.seen, false);
///         seen.then(|| {
///             GeospatialStatistics::new(Some(BoundingBox::new(-180.0, 180.0, -90.0, 90.0)), None)
///         })
///     }
/// }
///
/// let options = WriteOptions::new().with_geo_stats(|descr| match descr.logical_type() {
///     Some(LogicalType::Geometry(_)) => Some(Box::new(WkbGeometryBounder::new())),
///     Some(LogicalType::Geography(_)) => Some(Box::new(ConstantGeographyBounder::default())),
///     _ => None,
/// });
/// assert!(options.has_custom_geo_stats());
/// ```
pub trait GeoStatsAccumulator: Send + fmt::Debug {
    /// Observes one non-null WKB value in the active column chunk.
    fn update_wkb(&mut self, wkb: &[u8]);

    /// Resets the accumulator to an empty valid state for the next chunk or
    /// after discarding a speculative dictionary.
    fn reset(&mut self);

    /// Finalizes the active chunk's [`GeospatialStatistics`] and resets the
    /// accumulator for the next chunk.
    ///
    /// Return `None` when the chunk had no valid values, encountered malformed
    /// input, or otherwise has no geospatial statistics to emit.
    fn finish(&mut self) -> Option<GeospatialStatistics>;
}

impl GeoStatsAccumulator for WkbGeometryBounder {
    #[inline]
    fn update_wkb(&mut self, wkb: &[u8]) {
        WkbGeometryBounder::update_wkb(self, wkb);
    }

    #[inline]
    fn reset(&mut self) {
        WkbGeometryBounder::reset(self);
    }

    #[inline]
    fn finish(&mut self) -> Option<GeospatialStatistics> {
        WkbGeometryBounder::finish(self)
    }
}

/// Internal chunk-level geospatial statistics accumulator used by byte-array
/// column encoders.
///
/// Keeps the default planar `GEOMETRY` path monomorphic (no virtual dispatch)
/// while still permitting user-supplied accumulators configured via
/// [`WriteOptions::with_geo_stats`](crate::WriteOptions::with_geo_stats).
#[derive(Debug)]
pub(crate) enum GeoStats {
    Geometry(Box<WkbGeometryBounder>),
    Custom(Box<dyn GeoStatsAccumulator>),
}

impl GeoStats {
    /// Creates the default accumulator for `descr`: a boxed
    /// [`WkbGeometryBounder`] for [`LogicalType::Geometry`], or `None` for
    /// [`LogicalType::Geography`] and non-geospatial columns.
    pub(crate) fn default_for(descr: &ColumnDescriptor) -> Option<Self> {
        match descr.logical_type() {
            Some(LogicalType::Geometry(_)) => {
                Some(Self::Geometry(Box::new(WkbGeometryBounder::new())))
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn update_wkb(&mut self, wkb: &[u8]) {
        match self {
            Self::Geometry(acc) => acc.update_wkb(wkb),
            Self::Custom(acc) => acc.update_wkb(wkb),
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        match self {
            Self::Geometry(acc) => acc.reset(),
            Self::Custom(acc) => acc.reset(),
        }
    }

    #[inline]
    pub(crate) fn finish(&mut self) -> Option<GeospatialStatistics> {
        match self {
            Self::Geometry(acc) => acc.finish(),
            Self::Custom(acc) => acc.finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_format::geospatial::BoundingBox;
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{EdgeInterpolationAlgorithm, PhysicalType, Repetition};

    use super::*;

    fn single_column(logical_type: Option<LogicalType>) -> Arc<ColumnDescriptor> {
        let mut leaf = PrimitiveType::builder("col", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL);
        if let Some(lt) = logical_type {
            leaf = leaf.with_logical_type(lt);
        }
        let root = GroupType::builder("root")
            .with_fields(vec![leaf.build().unwrap().into()])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);
        Arc::clone(&schema.columns()[0])
    }

    fn wkb_point_2d(x: f64, y: f64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(21);
        buf.push(1);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
        buf
    }

    #[test]
    fn default_geo_stats_handles_geometry_only() {
        let geom = single_column(Some(LogicalType::geometry(None)));
        let mut acc = GeoStats::default_for(&geom).expect("Geometry should create a bounder");
        acc.update_wkb(&wkb_point_2d(1.5, -2.5));
        acc.update_wkb(&wkb_point_2d(3.0, 4.5));
        let stats = acc.finish().expect("valid points produce stats");
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(1.5, 3.0, -2.5, 4.5)));
        assert_eq!(stats.geospatial_types(), Some(&[1][..]));
        // Finish resets state for the next chunk.
        assert_eq!(acc.finish(), None);

        let geom_crs = single_column(Some(LogicalType::geometry(Some("EPSG:3857".to_string()))));
        assert!(GeoStats::default_for(&geom_crs).is_some());

        let geog = single_column(Some(LogicalType::geography(
            None,
            Some(EdgeInterpolationAlgorithm::SPHERICAL),
        )));
        assert!(GeoStats::default_for(&geog).is_none());

        let string = single_column(Some(LogicalType::String));
        assert!(GeoStats::default_for(&string).is_none());

        let plain_bin = single_column(None);
        assert!(GeoStats::default_for(&plain_bin).is_none());
    }

    #[test]
    fn wkb_bounder_trait_reset_clears_poisoned_and_accumulated_state() {
        let mut acc: Box<dyn GeoStatsAccumulator> = Box::new(WkbGeometryBounder::new());
        acc.update_wkb(&wkb_point_2d(10.0, 20.0));
        acc.update_wkb(&[0xff, 0x00]); // corrupt WKB poisons chunk
        assert_eq!(acc.finish(), None);

        // Reset (and finish) leaves accumulator ready for the next chunk.
        acc.update_wkb(&wkb_point_2d(-1.0, 2.0));
        acc.reset();
        assert_eq!(acc.finish(), None);

        acc.update_wkb(&wkb_point_2d(5.0, 6.0));
        let stats = acc.finish().unwrap();
        assert_eq!(stats.bbox(), Some(&BoundingBox::new(5.0, 5.0, 6.0, 6.0)));
        assert_eq!(stats.geospatial_types(), Some(&[1][..]));
    }
}
