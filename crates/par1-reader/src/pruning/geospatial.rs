//! Geospatial bounding-box row-group pruning helpers for `GEOMETRY` and
//! `GEOGRAPHY` columns.
//!
//! Normal scans configured with
//! [`ScanOptions::with_filter`](crate::ScanOptions::with_filter) and
//! [`ColumnSelector::bbox_intersects`](crate::ColumnSelector::bbox_intersects)
//! apply geospatial row-group pruning and row-level WKB evaluation
//! automatically. Use the helpers in this module when implementing custom
//! row-group skipping (for example in a query engine that evaluates exact
//! spatial predicates over decoded `GEOMETRY` or `GEOGRAPHY` batches).

use par1_format::errors::{ParquetError, Result};
pub use par1_format::geospatial::{BoundingBox, GeospatialStatistics};
use par1_format::metadata::ColumnChunk;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{LogicalType, PhysicalType};
use par1_ir::geospatial::{GeospatialKind, is_point_only_geospatial_types, validate_query_bbox};
pub use par1_ir::geospatial::{geography_bbox_may_intersect, geometry_bbox_may_intersect};
use par1_ir::pred::ColumnSelector;
use par1_ir::schema::ParquetFieldKind;

use crate::file::ParquetFile;

/// Evaluates whether a chunk's [`GeospatialStatistics`] can safely rule out
/// intersection with `query` using the same soundness rules shared by
/// [`row_group_may_match_bbox`], [`prune_row_groups_by_bbox`], and scan-time
/// [`ColumnSelector::bbox_intersects`] pruning:
///
/// - For `GEOGRAPHY`, prunes only when `geospatial_types` proves every
///   non-null value is a point or multipoint; non-point or unknown types fail
///   closed (`true`) so vertex-only boxes written by third-party tools never
///   drop geodesic lines or polygons.
/// - For `GEOMETRY`, a wrapped-`X` box (`xmin > xmax`) prunes along `X` only
///   when `geospatial_types` is point-only; non-point or unknown wrapped boxes
///   fail closed on `X` (while still checking `xmin`/`xmax` finiteness and
///   pruning disjoint `Y`/`Z`/`M` ranges).
pub(crate) fn geospatial_stats_may_match_bbox(
    geo: &GeospatialStatistics,
    query: &BoundingBox,
    kind: GeospatialKind,
) -> bool {
    let Some(chunk_bbox) = geo.bbox() else {
        return true;
    };
    match kind {
        GeospatialKind::Geography => {
            if !is_point_only_geospatial_types(geo.geospatial_types()) {
                true
            } else {
                geography_bbox_may_intersect(chunk_bbox, query)
            }
        }
        GeospatialKind::Geometry => {
            if chunk_bbox.xmin() > chunk_bbox.xmax()
                && !is_point_only_geospatial_types(geo.geospatial_types())
            {
                // Wrapped-X `GEOMETRY` pruning (`xmin > xmax`) is only sound when every
                // value is a `Point` or `MultiPoint`. Non-point planar geometries such
                // as `LineString` or `Polygon` can span across the interior X gap
                // `(xmax, xmin)`. Fail closed on X while preserving finiteness checks
                // and Y/Z/M range pruning.
                if !chunk_bbox.xmin().is_finite() || !chunk_bbox.xmax().is_finite() {
                    true
                } else {
                    let mut yzm_only = BoundingBox::new(
                        query.xmin(),
                        query.xmax(),
                        chunk_bbox.ymin(),
                        chunk_bbox.ymax(),
                    );
                    if let Some((zmin, zmax)) = chunk_bbox.z_range() {
                        yzm_only = yzm_only.with_z_range(zmin, zmax);
                    }
                    if let Some((mmin, mmax)) = chunk_bbox.m_range() {
                        yzm_only = yzm_only.with_m_range(mmin, mmax);
                    }
                    geometry_bbox_may_intersect(&yzm_only, query)
                }
            } else {
                geometry_bbox_may_intersect(chunk_bbox, query)
            }
        }
    }
}

/// Evaluates whether a single row-group column `chunk` (described by `descr`)
/// may contain rows whose geospatial value intersects `query` (or are NULL
/// when `null_allowed` is `true`).
///
/// Returns `Ok(false)` only when the chunk's metadata proves no row can match:
/// - The column is nullable (`descr.max_def_level() > 0`), all values in the
///   chunk are proven NULL (`null_count == num_values > 0`, with no
///   contradictory non-empty [`GeospatialStatistics`]), and `null_allowed` is
///   `false`. Impossible `null_count > num_values` is treated as unknown
///   (fail-closed). For `REQUIRED` columns (`descr.max_def_level() == 0`),
///   NULLs cannot exist physically, so effective `null_count` is `0` regardless
///   of missing or corrupt footer `Statistics`.
/// - The column is a `BYTE_ARRAY` annotated as `GEOMETRY` or `GEOGRAPHY`, the
///   chunk cannot match via NULLs (`!null_allowed` or effective
///   `null_count == 0`), and its [`GeospatialStatistics`] safely proves
///   disjointness from `query`:
///   - `GEOGRAPHY` prunes only when `geospatial_types` is point-only (`Point`
///     / `MultiPoint` across 2D/Z/M/ZM); non-point or missing types fail closed
///     (`Ok(true)`) so vertex-only boxes never drop spherical edges or polygons.
///   - `GEOMETRY` wrapped-`X` boxes (`xmin > xmax`) prune on `X` only when
///     `geospatial_types` is point-only; non-point or missing types fail closed
///     on `X` while still pruning disjoint `Y`/`Z`/`M` ranges.
///
/// This uses the exact same soundness gate as built-in
/// [`ColumnSelector::bbox_intersects`] scan pruning. Callers that explicitly
/// trust raw stored coverage boxes (for example, geodesic boxes emitted by a
/// known writer) can inspect
/// [`StatisticsConverter::row_group_geospatial_statistics`](super::StatisticsConverter::row_group_geospatial_statistics)
/// and evaluate [`geometry_bbox_may_intersect`] or [`geography_bbox_may_intersect`]
/// directly.
///
/// Fails closed (`Ok(true)`) whenever geospatial statistics or `bbox` are
/// absent, `bbox` is malformed (`NaN`, `±Inf`, inverted `Y`, or outside
/// `[-180, 180] × [-90, 90]` for `GEOGRAPHY`), or `descr` is not a geospatial
/// column.
///
/// # Errors
///
/// Returns
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `query` has non-finite bounds or inverted `Y`, `Z`, or `M`.
pub fn row_group_may_match_bbox(
    chunk: &ColumnChunk<'_>,
    descr: &ColumnDescriptor,
    query: &BoundingBox,
    null_allowed: bool,
) -> Result<bool> {
    validate_query_bbox(query)?;

    let is_required = descr.max_def_level() == 0;
    let num_values = u64::try_from(chunk.num_values()).ok();
    let geo_stats = chunk.geospatial_statistics();
    let raw_null_count = chunk.statistics().and_then(|s| s.null_count());
    if !is_required && matches!((num_values, raw_null_count), (Some(nv), Some(nc)) if nc > nv) {
        return Ok(true);
    }
    let null_count = if is_required { Some(0) } else { raw_null_count };
    let all_null = !is_required
        && matches!((num_values, null_count), (Some(nv), Some(nc)) if nv > 0 && nc == nv);
    if all_null {
        if geo_stats.is_some_and(|g| !g.is_empty()) {
            return Ok(true);
        }
        return Ok(null_allowed);
    }
    if null_allowed && null_count != Some(0) {
        return Ok(true);
    }

    if descr.physical_type() != PhysicalType::BYTE_ARRAY {
        return Ok(true);
    }
    let Some(geo) = geo_stats else {
        return Ok(true);
    };
    match descr.logical_type() {
        Some(LogicalType::Geometry(_)) => Ok(geospatial_stats_may_match_bbox(
            geo,
            query,
            GeospatialKind::Geometry,
        )),
        Some(LogicalType::Geography(_)) => Ok(geospatial_stats_may_match_bbox(
            geo,
            query,
            GeospatialKind::Geography,
        )),
        _ => Ok(true),
    }
}

/// Evaluates which row groups of `file` may contain rows whose `column`
/// intersects `query` (or are NULL when `null_allowed` is `true`).
///
/// Returns a `Vec<bool>` of length `file.as_ref().num_row_groups()`, where
/// `true` means the row group must be kept and `false` means it can be safely
/// skipped. Evaluates each row group with [`row_group_may_match_bbox`] (using
/// the same point-only soundness guards as scan-time
/// [`ColumnSelector::bbox_intersects`] pruning) and decodes only `column`'s
/// chunks on demand in [`FooterMode::Lazy`](crate::FooterMode::Lazy).
///
/// Accepts any `&impl AsRef<ParquetFile>`, including `&ParquetFile` and
/// wrapper types such as `par1_arrow::reader::ParquetFile`.
///
/// # Errors
///
/// Returns
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `query` is invalid or `column` does not unambiguously select a single
/// leaf column.
pub fn prune_row_groups_by_bbox(
    file: &impl AsRef<ParquetFile>,
    column: impl Into<ColumnSelector>,
    query: &BoundingBox,
    null_allowed: bool,
) -> Result<Vec<bool>> {
    validate_query_bbox(query)?;
    let file = file.as_ref();
    let selector = column.into();
    let leaf = resolve_selector_leaf(file, &selector)?;
    let descr = file.parquet_schema().column(leaf);
    let footer = file.footer_view();
    let num_rgs = footer.num_row_groups();
    let mut keep = Vec::with_capacity(num_rgs);
    for rg in 0..num_rgs {
        let rg_meta = footer.row_group(rg);
        let may_match = if leaf < rg_meta.num_columns() {
            let chunk = rg_meta.try_column(leaf)?;
            row_group_may_match_bbox(&chunk, descr, query, null_allowed)?
        } else {
            true
        };
        keep.push(may_match);
    }
    Ok(keep)
}

fn resolve_selector_leaf(file: &ParquetFile, selector: &ColumnSelector) -> Result<usize> {
    match selector {
        ColumnSelector::Name(name) => {
            let mut flat_matches = Vec::new();
            let mut nested_match = false;
            for field in file.leaf_mapping().mapping().fields() {
                if field.field().name() == name {
                    match field.kind() {
                        ParquetFieldKind::Primitive { leaf } => flat_matches.push(*leaf),
                        _ => nested_match = true,
                    }
                }
            }
            match flat_matches.as_slice() {
                [leaf] => Ok(*leaf),
                [] if nested_match => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column {name:?} is a nested column; use ColumnSelector::path to select a nested leaf"
                ))),
                [] => Err(ParquetError::invalid_input_fmt(format_args!(
                    "The schema has no flat column named {name:?}"
                ))),
                _ => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column name {name:?} is ambiguous ({} matching columns)",
                    flat_matches.len()
                ))),
            }
        }
        ColumnSelector::Leaf(_) | ColumnSelector::Path(_) | ColumnSelector::FieldId(_) => {
            Ok(file.column(selector.clone())?.leaf_index())
        }
        _ => crate::nyi(format_args!("ColumnSelector variant {selector:?}")),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use arrow_array::{ArrayRef, BinaryArray, Int32Array, RecordBatch, StructArray};
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use bytes::Bytes;
    use par1_format::metadata::{MetadataOptions, decode_footer, encode_footer};
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{EdgeInterpolationAlgorithm, LogicalType, PhysicalType, Repetition};
    use par1_ir::geospatial::{WkbGeometryBounder, wkb_matches_bbox};
    use par1_ir::schema::{IrField, IrSchema, IrType};
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    use super::*;
    use crate::driver::ParquetReader;
    use crate::file::ParquetFile;
    use crate::filter::{DynamicPredicateSource, ScanFilter, ValuePredicate, col};
    use crate::pruning::StatisticsConverter;
    use crate::scan::{ScanOptions, ScanPoll, SkipReason};
    use crate::settings::{
        Columns, FooterMode, FooterOptions, OpenOptions, PageIndexPolicy, PruningOptions, Rows,
        SchemaOptions,
    };

    fn wkb_point(coords: &[f64], dim_offset: u32, le: bool) -> Vec<u8> {
        let mut out = vec![u8::from(le)];
        let code = dim_offset + 1;
        out.extend_from_slice(&if le {
            code.to_le_bytes()
        } else {
            code.to_be_bytes()
        });
        for &c in coords {
            out.extend_from_slice(&if le { c.to_le_bytes() } else { c.to_be_bytes() });
        }
        out
    }

    fn wkb_linestring(pts: &[&[f64]], dim_offset: u32, le: bool) -> Vec<u8> {
        let mut out = vec![u8::from(le)];
        let code = dim_offset + 2;
        out.extend_from_slice(&if le {
            code.to_le_bytes()
        } else {
            code.to_be_bytes()
        });
        let n = pts.len() as u32;
        out.extend_from_slice(&if le { n.to_le_bytes() } else { n.to_be_bytes() });
        for pt in pts {
            for &c in *pt {
                out.extend_from_slice(&if le { c.to_le_bytes() } else { c.to_be_bytes() });
            }
        }
        out
    }

    fn wkb_multipoint(parts: &[Vec<u8>], le: bool) -> Vec<u8> {
        let mut out = vec![u8::from(le)];
        let code = 4_u32;
        out.extend_from_slice(&if le {
            code.to_le_bytes()
        } else {
            code.to_be_bytes()
        });
        let n = parts.len() as u32;
        out.extend_from_slice(&if le { n.to_le_bytes() } else { n.to_be_bytes() });
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }

    /// Rewrites the footer of `raw` with an updated schema and per-row-group
    /// mutations (appending the new footer so existing page/index offsets stay
    /// untouched and valid).
    fn no_pruning() -> PruningOptions {
        let mut p = PruningOptions::ALL;
        p.row_group_stats = false;
        p.page_index = false;
        p.dictionary_pages = false;
        p.bloom_filters = false;
        p
    }

    fn rewrite_parquet_footer(
        raw: &[u8],
        new_schema: SchemaDescriptor,
        mutate_rgs: impl FnOnce(&mut [par1_format::metadata::RowGroupMetadata]),
    ) -> Bytes {
        let footer = decode_footer(raw, &MetadataOptions::new()).unwrap();
        let mut rgs = footer.row_groups().to_vec();
        mutate_rgs(&mut rgs);
        let mut out = raw.to_vec();
        encode_footer(&mut out, footer.properties(), &new_schema, &rgs, true).unwrap();
        Bytes::from(out)
    }

    #[derive(Clone)]
    enum GeoStatsSpec {
        Auto,
        Custom(Option<GeospatialStatistics>),
    }

    #[derive(Clone)]
    struct RowGroupSpec {
        rows: Vec<(i32, Option<Vec<u8>>)>,
        geo_stats: GeoStatsSpec,
        drop_statistics: bool,
        preserve_column_index: bool,
    }

    impl RowGroupSpec {
        fn auto(rows: Vec<(i32, Option<Vec<u8>>)>) -> Self {
            Self {
                rows,
                geo_stats: GeoStatsSpec::Auto,
                drop_statistics: false,
                preserve_column_index: false,
            }
        }
    }

    /// Builds a real multi-row-group Parquet file `(id: INT32, geom: BYTE_ARRAY)`
    /// with the chosen logical type (`Geometry` / `Geography`), encoding, and
    /// per-row-group `GeospatialStatistics` / `Statistics` / `PageIndex` / `BloomFilter`.
    fn build_flat_geo_file(
        rgs: &[RowGroupSpec],
        logical_type: Option<LogicalType>,
        dictionary: bool,
        with_bloom: bool,
        with_page_index: bool,
    ) -> Bytes {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("geom", DataType::Binary, true),
        ]));
        let mut builder = WriterProperties::builder()
            .set_dictionary_enabled(dictionary)
            .set_bloom_filter_enabled(with_bloom)
            .set_statistics_enabled(if with_page_index {
                EnabledStatistics::Page
            } else {
                EnabledStatistics::Chunk
            })
            .set_data_page_row_count_limit(2)
            .set_max_row_group_row_count(Some(1024));
        if with_page_index {
            builder = builder.set_column_index_truncate_length(None);
        }
        let mut raw = Vec::new();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            &mut raw,
            Arc::clone(&schema),
            Some(builder.build()),
        )
        .unwrap();
        for rg in rgs {
            let ids: Int32Array = rg.rows.iter().map(|(id, _)| *id).collect();
            let geoms: BinaryArray = rg.rows.iter().map(|(_, g)| g.as_deref()).collect();
            let batch =
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(geoms)])
                    .unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();

        let id_prim = PrimitiveType::builder("id", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .with_id(10)
            .build()
            .unwrap();
        let mut geom_builder = PrimitiveType::builder("geom", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(20);
        if let Some(lt) = logical_type {
            geom_builder = geom_builder.with_logical_type(lt);
        }
        let root = GroupType::builder("arrow_schema")
            .with_fields(vec![id_prim.into(), geom_builder.build().unwrap().into()])
            .build()
            .unwrap();
        let new_schema = SchemaDescriptor::new(root);

        rewrite_parquet_footer(&raw, new_schema, |rg_metas| {
            assert_eq!(rg_metas.len(), rgs.len());
            for (rg_meta, spec) in rg_metas.iter_mut().zip(rgs.iter()) {
                let mut col = rg_meta.column_mut(1);
                let geo_stats = match &spec.geo_stats {
                    GeoStatsSpec::Custom(overridden) => overridden.clone(),
                    GeoStatsSpec::Auto => {
                        let mut bounder = WkbGeometryBounder::new();
                        for (_, g) in &spec.rows {
                            if let Some(wkb) = g {
                                bounder.update_wkb(wkb);
                            }
                        }
                        bounder.finish()
                    }
                };
                col.set_geospatial_statistics(geo_stats);
                if spec.drop_statistics {
                    col.set_statistics(None);
                } else {
                    let nulls = spec.rows.iter().filter(|(_, g)| g.is_none()).count() as u64;
                    col.set_statistics(Some(
                        par1_format::statistics::Statistics::new(None, None)
                            .with_raw_min_is_exact(None)
                            .with_raw_max_is_exact(None)
                            .with_null_count(Some(nulls)),
                    ));
                }
                if !spec.preserve_column_index {
                    col.set_column_index_offset(None);
                    col.set_column_index_length(None);
                }
            }
        })
    }

    fn read_ids(
        file: &ParquetFile,
        bytes: &Bytes,
        opts: ScanOptions,
    ) -> (Vec<i32>, Vec<(usize, SkipReason)>) {
        // Drive ParquetScan directly so we capture every RowGroupSkipped event
        // and also verify exact parity against ParquetReader.
        let mut scan = file.scan(opts.clone()).unwrap();
        let mut scan_ids = Vec::new();
        let mut skipped = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(batch) => {
                    let ids = batch.column(0).unwrap().as_scalar_slice::<i32>().unwrap();
                    scan_ids.extend_from_slice(ids);
                }
                ScanPoll::NeedIo => {
                    reqs.clear();
                    scan.drain_requests(&mut reqs);
                    assert!(!reqs.is_empty());
                    for req in &reqs {
                        let start = req.range.start as usize;
                        let end = req.range.end as usize;
                        scan.complete(req.id, bytes.slice(start..end)).unwrap();
                    }
                    reqs.clear();
                }
                ScanPoll::RowGroupSkipped { row_group, reason } => {
                    skipped.push((row_group, reason));
                }
                ScanPoll::Finished => break,
            }
        }

        let reader_ids: Vec<i32> = file
            .scan(opts)
            .unwrap()
            .into_reader(bytes.clone())
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .unwrap()
                    .as_scalar_slice::<i32>()
                    .unwrap()
                    .to_vec()
            })
            .collect();
        assert_eq!(
            scan_ids, reader_ids,
            "ParquetScan and ParquetReader must agree"
        );
        (scan_ids, skipped)
    }

    fn reference_ids(
        rgs: &[RowGroupSpec],
        query: &BoundingBox,
        is_geography: bool,
        null_allowed: bool,
    ) -> Vec<i32> {
        let kind = if is_geography {
            GeospatialKind::Geography
        } else {
            GeospatialKind::Geometry
        };
        let mut expected = Vec::new();
        for rg in rgs {
            for (id, g) in &rg.rows {
                let pass = match g {
                    None => null_allowed,
                    Some(wkb) => wkb_matches_bbox(wkb, query, kind),
                };
                if pass {
                    expected.push(*id);
                }
            }
        }
        expected
    }

    #[test]
    fn geometry_end_to_end_pruning_dict_plain_wraparound_zm_nulls_and_fail_closed() {
        let rgs = vec![
            // RG 0: points near origin + empty geometries + NULL row.
            RowGroupSpec::auto(vec![
                (1, Some(wkb_point(&[1.0, 2.0], 0, true))),
                (2, Some(wkb_point(&[f64::NAN, f64::NAN], 0, true))),
                (3, Some(wkb_linestring(&[], 0, false))),
                (4, None),
                (5, Some(wkb_point(&[8.0, 9.0], 0, false))),
            ]),
            // RG 1: null-free XYZ/XYM/XYZM geometries near (100..110, 100..110).
            RowGroupSpec::auto(vec![
                (10, Some(wkb_point(&[102.0, 103.0, 50.0], 1000, true))),
                (11, Some(wkb_point(&[105.0, 106.0, 5.0], 2000, false))),
                (12, Some(wkb_point(&[108.0, 109.0, 60.0, 7.0], 3000, true))),
            ]),
            // RG 2: antimeridian MultiPoint with wrapped chunk bbox [175, -175].
            RowGroupSpec {
                rows: vec![
                    (
                        20,
                        Some(wkb_multipoint(
                            &[
                                wkb_point(&[175.0, 0.0], 0, true),
                                wkb_point(&[-175.0, 0.0], 0, false),
                            ],
                            true,
                        )),
                    ),
                    (21, Some(wkb_point(&[178.0, 2.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(175.0, -175.0, -2.0, 2.0)),
                    Some(vec![1, 4]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 3: all-null chunk (geo_stats = None, null_count = 3).
            RowGroupSpec::auto(vec![(30, None), (31, None), (32, None)]),
            // RG 4: corrupt WKB + +Inf coordinate -> poisoned/omitted geo_stats (fail closed).
            RowGroupSpec::auto(vec![
                (40, Some(vec![0x02, 1, 0, 0, 0])), // invalid byte order -> fails closed
                (41, Some(wkb_point(&[f64::INFINITY, 500.0], 0, true))),
            ]),
            // RG 5: Statistics omitted (like early arrow-cpp), GeospatialStatistics present.
            RowGroupSpec {
                rows: vec![
                    (50, Some(wkb_point(&[500.0, 500.0], 0, true))),
                    (51, Some(wkb_point(&[505.0, 505.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Auto,
                drop_statistics: true,
                preserve_column_index: false,
            },
            // RG 6: corrupt footer bbox (NaN / inverted Y) -> must fail closed, never prune.
            RowGroupSpec {
                rows: vec![(60, Some(wkb_point(&[5.0, 5.0], 0, true)))],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(900.0, 910.0, 50.0, 10.0)), // inverted Y
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
        ];

        for (dictionary, force_views, footer_mode) in [
            (true, false, FooterMode::Eager),
            (false, false, FooterMode::Lazy),
            (false, true, FooterMode::Lazy),
        ] {
            let bytes = build_flat_geo_file(
                &rgs,
                Some(LogicalType::geometry(None)),
                dictionary,
                true,
                true,
            );
            let open_opts = OpenOptions::new()
                .with_footer(FooterOptions::new().with_footer_mode(footer_mode))
                .with_schema(SchemaOptions::new().with_force_view_types(force_views))
                .with_page_index(PageIndexPolicy::Optional);
            let file = ParquetFile::open(&bytes, open_opts).unwrap();

            // Check lazy decoding in Lazy mode: pruning only touches leaf 1 ("geom").
            if footer_mode == FooterMode::Lazy {
                assert_eq!(file.footer().decoded_chunk_count(), Some(0));
            }

            let queries = [
                // Matches RG 0 and RG 6; prunes RG 1, RG 2 (wrapped gap!), RG 3 (all-null), RG 5 (no Statistics!).
                BoundingBox::new(0.0, 10.0, 0.0, 10.0),
                // Wrapped query around antimeridian: matches RG 2; prunes RG 0, RG 1, RG 3, RG 5.
                BoundingBox::new(170.0, -170.0, -5.0, 5.0),
                // 3D Z query: matches RG 1 (Z=50..60); prunes RG 0, RG 2, RG 3, RG 5.
                BoundingBox::new(100.0, 110.0, 100.0, 110.0).with_z_range(45.0, 55.0),
                // Disjoint Z query on RG 1: prunes RG 1 via Z stats!
                BoundingBox::new(100.0, 110.0, 100.0, 110.0).with_z_range(90.0, 99.0),
                // Disjoint M query on RG 1: prunes RG 1 via M stats!
                BoundingBox::new(100.0, 110.0, 100.0, 110.0).with_m_range(20.0, 30.0),
            ];

            for query in queries {
                for null_allowed in [false, true] {
                    // Low-level APIs must agree with each other.
                    let low_level =
                        prune_row_groups_by_bbox(&file, "geom", &query, null_allowed).unwrap();
                    let conv = StatisticsConverter::for_name(&file, "geom").unwrap();
                    let all_rgs: Vec<usize> = (0..rgs.len()).collect();
                    let conv_keep = conv
                        .row_group_bbox_may_intersect(&all_rgs, &query, null_allowed)
                        .unwrap();
                    assert_eq!(low_level, conv_keep);

                    let cond = if null_allowed {
                        col("geom").bbox_intersects(query).or_null()
                    } else {
                        col("geom").bbox_intersects(query)
                    };
                    let expected = reference_ids(&rgs, &query, false, null_allowed);

                    for batch_size in [1, 3, 1024] {
                        let (pruned_ids, skipped) = read_ids(
                            &file,
                            &bytes,
                            ScanOptions::new()
                                .with_columns(Columns::names(["id"]))
                                .with_filter(cond.clone())
                                .with_batch_size(batch_size),
                        );
                        let (unpruned_ids, unpruned_skipped) = read_ids(
                            &file,
                            &bytes,
                            ScanOptions::new()
                                .with_columns(Columns::names(["id"]))
                                .with_filter(cond.clone())
                                .with_pruning(no_pruning())
                                .with_batch_size(batch_size),
                        );
                        assert_eq!(pruned_ids, expected, "query={query:?} null={null_allowed}");
                        assert_eq!(unpruned_ids, expected);
                        assert!(
                            unpruned_skipped
                                .iter()
                                .all(|(_, r)| *r == SkipReason::FilteredOut),
                            "unpruned scan must not skip via metadata pruning: {unpruned_skipped:?}"
                        );

                        // Every row group pruned by low-level API is also skipped by ScanFilter::Expr.
                        let skipped_rgs: Vec<usize> = skipped
                            .iter()
                            .filter(|(_, r)| *r == SkipReason::StatsPruned)
                            .map(|(rg, _)| *rg)
                            .collect();
                        let expected_skipped: Vec<usize> = low_level
                            .iter()
                            .enumerate()
                            .filter(|&(_, &keep)| !keep)
                            .map(|(i, _)| i)
                            .collect();
                        assert_eq!(
                            skipped_rgs, expected_skipped,
                            "low-level pruning must match ScanFilter::Expr skipping for query={query:?} null={null_allowed}"
                        );
                    }
                }
            }

            // Verify lazy mode did NOT decode unrelated column 0 when only low-level pruning ran
            // on a fresh lazy file.
            if footer_mode == FooterMode::Lazy {
                let fresh = ParquetFile::open(
                    &bytes,
                    OpenOptions::new()
                        .with_footer(FooterOptions::new().with_footer_mode(FooterMode::Lazy)),
                )
                .unwrap();
                let _ = prune_row_groups_by_bbox(&fresh, col("geom"), &queries[0], false).unwrap();
                assert_eq!(fresh.footer().decoded_chunk_count(), Some(rgs.len()));
            }
        }
    }

    #[test]
    fn geography_pruning_soundness_point_only_vs_lines() {
        let rgs = vec![
            // RG 0: Point/MultiPoint only near antimeridian with wrapped geodesic bbox.
            RowGroupSpec {
                rows: vec![
                    (1, Some(wkb_point(&[175.0, 0.0], 0, true))),
                    (
                        2,
                        Some(wkb_multipoint(
                            &[
                                wkb_point(&[178.0, 1.0], 0, true),
                                wkb_point(&[-178.0, -1.0], 0, true),
                            ],
                            true,
                        )),
                    ),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(175.0, -178.0, -1.0, 1.0)),
                    Some(vec![1, 4]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 1: LineString far away with geodesic coverage bbox in [50..60, 50..60].
            // Low-level API prunes RG 1; ScanFilter::Expr keeps RG 1 and fails closed on non-empty
            // line so with_pruning == without_pruning holds unconditionally.
            RowGroupSpec {
                rows: vec![
                    (
                        10,
                        Some(wkb_linestring(&[&[50.0, 50.0], &[60.0, 60.0]], 0, true)),
                    ),
                    (11, Some(wkb_linestring(&[], 0, true))), // empty line -> false!
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(50.0, 60.0, 50.0, 60.0)),
                    Some(vec![2]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 2: Out-of-domain Geography bbox (lon = 250) -> fail closed in BOTH low-level & Filter.
            RowGroupSpec {
                rows: vec![(20, Some(wkb_point(&[0.0, 0.0], 0, true)))],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(240.0, 250.0, 0.0, 5.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
        ];

        let bytes = build_flat_geo_file(
            &rgs,
            Some(LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::SPHERICAL),
            )),
            true,
            false,
            false,
        );
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let query = BoundingBox::new(-10.0, 10.0, -10.0, 10.0);

        // Unified soundness: prune_row_groups_by_bbox prunes ONLY point-only RG 0,
        // and fails closed on non-point RG 1 (line) and out-of-domain RG 2.
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &query, false).unwrap(),
            vec![false, true, true]
        );
        // Callers explicitly trusting raw geodesic coverage boxes can still call
        // geography_bbox_may_intersect directly via StatisticsConverter.
        let raw_stats = StatisticsConverter::for_name(&file, "geom")
            .unwrap()
            .row_group_geospatial_statistics(&[0, 1, 2])
            .unwrap();
        assert!(!geography_bbox_may_intersect(
            raw_stats[1].as_ref().unwrap().bbox().unwrap(),
            &query
        ));

        // ScanFilter::Expr prunes RG 0 (point-only), keeps RG 1 (line -> fails closed on id=10, drops empty id=11),
        // and keeps RG 2 (out-of-domain -> matches id=20).
        let (pruned, skipped) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(query)),
        );
        let (unpruned, _) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(query))
                .with_pruning(no_pruning()),
        );
        assert_eq!(pruned, vec![10, 20]);
        assert_eq!(unpruned, vec![10, 20]);
        assert_eq!(skipped, vec![(0, SkipReason::StatsPruned)]);
    }

    #[test]
    fn page_index_bloom_dynamic_unprojected_compound_and_renamed_schema() {
        let rgs = vec![
            RowGroupSpec {
                rows: vec![
                    (1, Some(wkb_point(&[5.0, 5.0], 0, true))),
                    (2, Some(wkb_point(&[6.0, 6.0], 0, true))),
                    (3, None),
                    (4, None),
                ],
                geo_stats: GeoStatsSpec::Auto,
                drop_statistics: false,
                // Deliberately keep non-compliant ColumnIndex + BloomFilter on GEOMETRY to prove
                // PageIndex & BloomFilter never panic or falsely prune!
                preserve_column_index: true,
            },
            RowGroupSpec {
                rows: vec![
                    (10, Some(wkb_point(&[100.0, 100.0], 0, true))),
                    (11, Some(wkb_point(&[105.0, 105.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Auto,
                drop_statistics: false,
                preserve_column_index: true,
            },
        ];

        let bytes = build_flat_geo_file(&rgs, Some(LogicalType::geometry(None)), true, true, true);
        let file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_page_index(PageIndexPolicy::Optional),
        )
        .unwrap();

        let q = BoundingBox::new(0.0, 10.0, 0.0, 10.0);

        // 1. PageIndex + BloomFilter present: never falsely prunes RG 0, prunes RG 1 cleanly,
        //    and all-null page (rows 3,4) in RG 0 is safely skipped when !or_null() and kept when or_null().
        let (ids, skipped) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q)),
        );
        assert_eq!(ids, vec![1, 2]);
        assert_eq!(skipped, vec![(1, SkipReason::StatsPruned)]);

        let (ids_null, skipped_null) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q).or_null()),
        );
        assert_eq!(ids_null, vec![1, 2, 3, 4]);
        // RG 1 has null_count == 0 and disjoint bbox -> pruned even with or_null()!
        assert_eq!(skipped_null, vec![(1, SkipReason::StatsPruned)]);

        // 2. Compound AND with scalar filter + two BboxIntersects on same leaf (must not
        //    intersect query boxes) + offset/limit + Rows selection.
        let (compound, _) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q))
                .with_filter(col("geom").bbox_intersects(BoundingBox::new(5.5, 10.0, 5.5, 10.0)))
                .with_filter(col("id").ge(2_i32)),
        );
        assert_eq!(compound, vec![2]);

        // 3. Unprojected filter column (Columns::none() row count only).
        let row_count: usize = ParquetReader::open_with(
            bytes.clone(),
            ScanOptions::new()
                .with_columns(Columns::none())
                .with_filter(col("geom").bbox_intersects(q)),
        )
        .unwrap()
        .map(|b| b.unwrap().num_rows())
        .sum();
        assert_eq!(row_count, 2);

        // 4. DynamicPredicateSource returning BboxIntersects prunes with DynamicFilterPruned.
        struct DynBbox {
            pred: Mutex<Option<ValuePredicate>>,
            generation: AtomicU64,
        }
        impl DynamicPredicateSource for DynBbox {
            fn snapshot(&self) -> crate::filter::PredicateSnapshot {
                let pred = self.pred.lock().unwrap();
                crate::filter::PredicateSnapshot::new(
                    self.generation.load(Ordering::Acquire),
                    pred.clone(),
                )
            }
            fn generation(&self) -> u64 {
                self.generation.load(Ordering::Acquire)
            }
        }
        let dyn_src = Arc::new(DynBbox {
            pred: Mutex::new(Some(ValuePredicate::BboxIntersects(q))),
            generation: AtomicU64::new(1),
        });
        let (dyn_ids, dyn_skipped) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(ScanFilter::dynamic(col("geom"), dyn_src)),
        );
        assert_eq!(dyn_ids, vec![1, 2]);
        assert_eq!(dyn_skipped, vec![(1, SkipReason::DynamicFilterPruned)]);

        // 5. Renamed column via with_requested_schema + ColumnSelector::FieldId / Leaf + offset/limit.
        let renamed_schema = IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false).with_metadata([(
                par1_ir::schema::PARQUET_FIELD_ID_META_KEY.into(),
                "10".into(),
            )]),
            IrField::new("location", IrType::BinaryView, true).with_metadata([(
                par1_ir::schema::PARQUET_FIELD_ID_META_KEY.into(),
                "20".into(),
            )]),
        ]);
        let renamed_file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_schema(
                SchemaOptions::new().with_field_matching(crate::FieldMatching::FieldId),
            ),
        )
        .unwrap()
        .with_requested_schema(&renamed_schema)
        .unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&renamed_file, "location", &q, false).unwrap(),
            vec![true, false]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&renamed_file, ColumnSelector::field_id(20), &q, false)
                .unwrap(),
            vec![true, false]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&renamed_file, ColumnSelector::leaf(1), &q, false).unwrap(),
            vec![true, false]
        );
        let (sliced, _) = read_ids(
            &renamed_file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("location").bbox_intersects(q))
                .with_rows(Rows::range(0..6))
                .with_offset(1)
                .with_limit(1),
        );
        assert_eq!(sliced, vec![2]);

        // 6. MetadataOptions::with_skip_geospatial_statistics(true) fails closed cleanly.
        let skipped_geo_file = ParquetFile::open(
            &bytes,
            OpenOptions::new().with_footer(
                FooterOptions::new()
                    .with_metadata(MetadataOptions::new().with_skip_geospatial_statistics(true)),
            ),
        )
        .unwrap();
        let conv = StatisticsConverter::for_name(&skipped_geo_file, "geom").unwrap();
        assert_eq!(
            conv.row_group_geospatial_statistics(&[0, 1]).unwrap(),
            vec![None, None]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&skipped_geo_file, "geom", &q, false).unwrap(),
            vec![true, true]
        );
    }

    #[test]
    fn struct_ancestor_null_synthesis_with_bbox_filter() {
        // optional struct s { required binary geom (GEOMETRY); }
        let geom_field = Arc::new(Field::new("geom", DataType::Binary, false));
        let struct_field = Arc::new(Field::new(
            "s",
            DataType::Struct(Fields::from(vec![Arc::clone(&geom_field)])),
            true,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            (*struct_field).clone(),
        ]));

        let make_batch = |ids: &[i32], geoms: &[Vec<u8>], valid: &[bool]| {
            let id_arr: ArrayRef = Arc::new(Int32Array::from(ids.to_vec()));
            let geom_arr: ArrayRef = Arc::new(BinaryArray::from_iter_values(geoms.iter()));
            let struct_arr: ArrayRef = Arc::new(StructArray::new(
                Fields::from(vec![Arc::clone(&geom_field)]),
                vec![geom_arr],
                Some(NullBuffer::from(valid.to_vec())),
            ));
            RecordBatch::try_new(Arc::clone(&schema), vec![id_arr, struct_arr]).unwrap()
        };

        let p_in = wkb_point(&[5.0, 5.0], 0, true);
        let p_out = wkb_point(&[50.0, 50.0], 0, true);

        let mut raw = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut raw, Arc::clone(&schema), None).unwrap();
        // RG 0: row 0 valid in-box, row 1 NULL struct (even though dummy child bytes are in-box!), row 2 valid out-of-box.
        writer
            .write(&make_batch(
                &[1, 2, 3],
                &[p_in.clone(), p_in, p_out.clone()],
                &[true, false, true],
            ))
            .unwrap();
        writer.flush().unwrap();
        // RG 1: all NULL structs.
        writer
            .write(&make_batch(
                &[10, 11],
                &[p_out.clone(), p_out],
                &[false, false],
            ))
            .unwrap();
        writer.flush().unwrap();
        writer.close().unwrap();

        let id_prim = PrimitiveType::builder("id", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let geom_prim = PrimitiveType::builder("geom", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::geometry(None))
            .build()
            .unwrap();
        let s_group = GroupType::builder("s")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![geom_prim.into()])
            .build()
            .unwrap();
        let root = GroupType::builder("arrow_schema")
            .with_fields(vec![id_prim.into(), s_group.into()])
            .build()
            .unwrap();

        let bytes = rewrite_parquet_footer(&raw, SchemaDescriptor::new(root), |rgs| {
            // RG 0: bbox covers [5..50, 5..50], null_count = 1.
            let mut c0 = rgs[0].column_mut(1);
            c0.set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(5.0, 50.0, 5.0, 50.0)),
                Some(vec![1]),
            )));
            c0.set_statistics(Some(
                par1_format::statistics::Statistics::new(None, None).with_null_count(Some(1)),
            ));
            c0.set_column_index_offset(None);
            c0.set_column_index_length(None);
            // RG 1: all-null structs -> null_count = 2, no geo_stats.
            let mut c1 = rgs[1].column_mut(1);
            c1.set_geospatial_statistics(None);
            c1.set_statistics(Some(
                par1_format::statistics::Statistics::new(None, None).with_null_count(Some(2)),
            ));
            c1.set_column_index_offset(None);
            c1.set_column_index_length(None);
        });

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let q = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
        let sel = ColumnSelector::path(["s", "geom"]);

        assert_eq!(
            prune_row_groups_by_bbox(&file, sel.clone(), &q, false).unwrap(),
            vec![true, false]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&file, sel.clone(), &q, true).unwrap(),
            vec![true, true]
        );

        let (ids_strict, skipped_strict) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(sel.bbox_intersects(q)),
        );
        assert_eq!(ids_strict, vec![1]);
        assert_eq!(skipped_strict, vec![(1, SkipReason::StatsPruned)]);

        let (ids_or_null, skipped_or_null) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(sel.bbox_intersects(q).or_null()),
        );
        assert_eq!(ids_or_null, vec![1, 2, 10, 11]);
        assert!(skipped_or_null.is_empty());

        // Passing the struct group name ("s") to prune_row_groups_by_bbox rejects with InvalidInput.
        let err = prune_row_groups_by_bbox(&file, "s", &q, false).unwrap_err();
        assert!(matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));
    }

    #[test]
    fn plain_binary_row_level_eval_and_geography_unknown_or_gc_types_fail_closed() {
        let q = BoundingBox::new(0.0, 10.0, 0.0, 10.0);

        // Plain unannotated BYTE_ARRAY with WKB bytes: low-level helper fails closed,
        // and ScanFilter::Expr (BboxIntersects) rejects unannotated plain binary with InvalidInput
        // so planar vs geodesic semantics are never guessed silently.
        let plain_rgs = vec![
            RowGroupSpec::auto(vec![
                (1, Some(wkb_point(&[5.0, 5.0], 0, true))),
                (2, Some(wkb_point(&[50.0, 50.0], 0, true))),
            ]),
            RowGroupSpec::auto(vec![(3, Some(wkb_point(&[100.0, 100.0], 0, true)))]),
        ];
        let plain_bytes = build_flat_geo_file(&plain_rgs, None, false, false, false);
        let plain_file = ParquetFile::open(&plain_bytes, OpenOptions::default()).unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&plain_file, "geom", &q, false).unwrap(),
            vec![true, true]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&plain_file, "id", &q, false).unwrap(),
            vec![true, true]
        );
        let err = plain_file
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(q)),
            )
            .unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "unannotated plain Binary must reject bbox_intersects: {err}"
        );

        // Opting in via requested planar Geometry schema enables row-level eval while keeping RG pruning fail-closed.
        let req_geom = IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false),
            IrField::new("geom", IrType::geometry(None), true),
        ]);
        let plain_geom_file = plain_file.with_requested_schema(&req_geom).unwrap();
        let (ids, skipped) = read_ids(
            &plain_geom_file,
            &plain_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q)),
        );
        assert_eq!(ids, vec![1]);
        assert!(
            skipped.iter().all(|(_, r)| *r == SkipReason::FilteredOut),
            "requested-schema plain Binary must not prune via geo_stats: {skipped:?}"
        );

        // Opting in via requested spherical Geography schema evaluates with geodesic fail-closed
        // semantics so a great-circle arc's latitude apex is never dropped.
        let spherical_plain_rgs = vec![RowGroupSpec::auto(vec![(
            1,
            Some(wkb_linestring(&[&[-60.0, 45.0], &[60.0, 45.0]], 0, true)),
        )])];
        let spherical_plain_bytes =
            build_flat_geo_file(&spherical_plain_rgs, None, false, false, false);
        let spherical_plain_file =
            ParquetFile::open(&spherical_plain_bytes, OpenOptions::default()).unwrap();
        let req_geog = IrSchema::new(vec![
            IrField::new("id", IrType::Int32, false),
            IrField::new("geom", IrType::geography(None, None), true),
        ]);
        let spherical_geog_file = spherical_plain_file
            .with_requested_schema(&req_geog)
            .unwrap();
        let apex_q = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);
        let (geog_plain_ids, _) = read_ids(
            &spherical_geog_file,
            &spherical_plain_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(apex_q)),
        );
        let (geog_plain_unpruned, _) = read_ids(
            &spherical_geog_file,
            &spherical_plain_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(apex_q))
                .with_pruning(no_pruning()),
        );
        assert_eq!(geog_plain_ids, vec![1]);
        assert_eq!(geog_plain_unpruned, vec![1]);

        // Invalid query bbox and unknown column name error with InvalidInput.
        assert!(matches!(
            prune_row_groups_by_bbox(
                &plain_file,
                "geom",
                &BoundingBox::new(0.0, 1.0, 5.0, 1.0),
                false
            )
            .unwrap_err()
            .kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));
        assert!(matches!(
            prune_row_groups_by_bbox(&plain_file, "missing", &q, false)
                .unwrap_err()
                .kind(),
            par1_format::errors::ParquetErrorKind::InvalidInput(_)
        ));

        // Geography with unknown geospatial_types (None) or GeometryCollection ([7]):
        // low-level API prunes on geodesic bbox, while ScanFilter::Expr fails closed on RG pruning.
        let geog_rgs = vec![
            RowGroupSpec {
                rows: vec![(1, Some(wkb_point(&[50.0, 50.0], 0, true)))],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(50.0, 50.0, 50.0, 50.0)),
                    None,
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            RowGroupSpec {
                rows: vec![(2, Some(wkb_point(&[50.0, 50.0], 0, true)))],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(50.0, 50.0, 50.0, 50.0)),
                    Some(vec![7]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
        ];
        let geog_bytes = build_flat_geo_file(
            &geog_rgs,
            Some(LogicalType::geography(None, None)),
            false,
            false,
            false,
        );
        let geog_file = ParquetFile::open(&geog_bytes, OpenOptions::default()).unwrap();
        // Unified soundness: non-point / unknown-type Geography chunks fail closed in both
        // prune_row_groups_by_bbox and scan filters.
        assert_eq!(
            prune_row_groups_by_bbox(&geog_file, "geom", &q, false).unwrap(),
            vec![true, true]
        );
        let conv = StatisticsConverter::for_name(&geog_file, "geom").unwrap();
        assert_eq!(
            conv.row_group_geospatial_statistics(&[0, 1]).unwrap().len(),
            2
        );
        assert!(conv.row_group_geospatial_statistics(&[99]).is_err());

        let (geog_ids, geog_skipped) = read_ids(
            &geog_file,
            &geog_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q)),
        );
        assert!(geog_ids.is_empty());
        assert!(
            geog_skipped
                .iter()
                .all(|(_, r)| *r == SkipReason::FilteredOut),
            "ScanFilter::Expr must not RG-prune Geography without point-only types: {geog_skipped:?}"
        );
    }

    #[test]
    fn required_column_corrupt_all_null_stats_never_drops_rows() {
        // Build a Parquet file with a REQUIRED (`max_def_level == 0`) GEOMETRY column
        // whose footer Statistics corruptly claim `null_count == num_values`.
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("geom", DataType::Binary, false),
        ]));
        let mut raw = Vec::new();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            &mut raw,
            Arc::clone(&schema),
            Some(
                WriterProperties::builder()
                    .set_statistics_enabled(EnabledStatistics::Chunk)
                    .build(),
            ),
        )
        .unwrap();
        let ids = Int32Array::from(vec![1, 2, 3]);
        let geoms = BinaryArray::from_iter_values([
            wkb_point(&[1.0, 1.0], 0, true),
            wkb_point(&[2.0, 2.0], 0, true),
            wkb_point(&[3.0, 3.0], 0, true),
        ]);
        writer
            .write(
                &RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(geoms)])
                    .unwrap(),
            )
            .unwrap();
        writer.close().unwrap();

        let id_prim = PrimitiveType::builder("id", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let geom_prim = PrimitiveType::builder("geom", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::geometry(None))
            .build()
            .unwrap();
        let root = GroupType::builder("arrow_schema")
            .with_fields(vec![id_prim.into(), geom_prim.into()])
            .build()
            .unwrap();

        let bytes = rewrite_parquet_footer(&raw, SchemaDescriptor::new(root), |rgs| {
            let mut c = rgs[0].column_mut(1);
            c.set_geospatial_statistics(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(1.0, 3.0, 1.0, 3.0)),
                Some(vec![1]),
            )));
            // Corrupt `null_count == num_values` on a REQUIRED column.
            c.set_statistics(Some(
                par1_format::statistics::Statistics::new(None, None).with_null_count(Some(3)),
            ));
            c.set_column_index_offset(None);
            c.set_column_index_length(None);
        });

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        assert_eq!(file.parquet_schema().column(1).max_def_level(), 0);

        let hit_q = BoundingBox::new(0.0, 10.0, 0.0, 10.0);
        let miss_q = BoundingBox::new(50.0, 60.0, 50.0, 60.0);

        // Low-level helper keeps hit_q and prunes miss_q (even with null_allowed = true).
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &hit_q, false).unwrap(),
            vec![true]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &miss_q, true).unwrap(),
            vec![false]
        );

        // Scan filters: bbox_intersects, is_not_null keep all rows; is_null prunes RG 0.
        let (bbox_ids, bbox_skips) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(hit_q)),
        );
        assert_eq!(bbox_ids, vec![1, 2, 3]);
        assert!(bbox_skips.is_empty());

        let (not_null_ids, not_null_skips) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").is_not_null()),
        );
        assert_eq!(not_null_ids, vec![1, 2, 3]);
        assert!(not_null_skips.is_empty());

        let (null_ids, null_skips) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").is_null()),
        );
        assert!(null_ids.is_empty());
        assert_eq!(null_skips, vec![(0, SkipReason::StatsPruned)]);

        // Disjoint bbox with `or_null()` still prunes because REQUIRED column has 0 NULLs.
        let (miss_ids, miss_skips) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(miss_q).or_null()),
        );
        assert!(miss_ids.is_empty());
        assert_eq!(miss_skips, vec![(0, SkipReason::StatsPruned)]);
    }

    #[test]
    fn wrapped_geometry_non_point_fails_closed_on_x_but_prunes_yzm() {
        let wrapped_xyz = BoundingBox::new(175.0, -175.0, 0.0, 2.0)
            .with_z_range(10.0, 20.0)
            .with_m_range(100.0, 200.0);
        let rgs = vec![
            // RG 0: LineString spanning across the antimeridian gap (175, 0) -> (-175, 0)
            RowGroupSpec {
                rows: vec![(
                    1,
                    Some(wkb_linestring(
                        &[&[175.0, 0.0, 15.0], &[-175.0, 0.0, 15.0]],
                        1000,
                        true,
                    )),
                )],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(wrapped_xyz),
                    Some(vec![1002]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 1: Point-only [1] with same wrapped bbox -> safe to prune on X gap
            RowGroupSpec {
                rows: vec![
                    (2, Some(wkb_point(&[175.0, 0.0, 15.0], 1000, true))),
                    (3, Some(wkb_point(&[-175.0, 0.0, 15.0], 1000, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(wrapped_xyz),
                    Some(vec![1001]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 2: Unknown geospatial_types (None) with wrapped bbox -> fail closed on X
            RowGroupSpec {
                rows: vec![(
                    4,
                    Some(wkb_linestring(
                        &[&[175.0, 1.0, 15.0], &[-175.0, 1.0, 15.0]],
                        1000,
                        true,
                    )),
                )],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(wrapped_xyz),
                    None,
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
        ];

        let bytes =
            build_flat_geo_file(&rgs, Some(LogicalType::geometry(None)), false, false, false);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        // Query in the interior X gap (-10..10) overlapping Y (0..2):
        let q_gap = BoundingBox::new(-10.0, 10.0, -10.0, 10.0);
        // Both prune_row_groups_by_bbox and ScanFilter::Expr prune ONLY point-only RG 1,
        // keeping RG 0 (LineString) and RG 2 (unknown types) so planar lines survive!
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &q_gap, false).unwrap(),
            vec![true, false, true]
        );
        // Disjoint Y, Z, and M still prune ALL 3 row groups via prune_row_groups_by_bbox too.
        for q_disjoint in [
            BoundingBox::new(-10.0, 10.0, 50.0, 60.0),
            BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_z_range(50.0, 60.0),
            BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_m_range(500.0, 600.0),
        ] {
            assert_eq!(
                prune_row_groups_by_bbox(&file, "geom", &q_disjoint, false).unwrap(),
                vec![false, false, false],
                "disjoint Y/Z/M query {q_disjoint:?} should prune all 3 RGs"
            );
        }
        // ScanFilter::Expr prunes ONLY point-only RG 1; keeps RG 0 & RG 2 so planar lines survive!
        let (pruned, skips) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q_gap)),
        );
        let (unpruned, _) = read_ids(
            &file,
            &bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(q_gap))
                .with_pruning(no_pruning()),
        );
        assert_eq!(pruned, vec![1, 4]);
        assert_eq!(unpruned, vec![1, 4]);
        assert_eq!(skips, vec![(1, SkipReason::StatsPruned)]);

        // Disjoint Y, Z, and M queries STILL prune ALL 3 row groups (including non-point RG 0 & RG 2)!
        for q_disjoint in [
            BoundingBox::new(-10.0, 10.0, 50.0, 60.0),
            BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_z_range(50.0, 60.0),
            BoundingBox::new(-10.0, 10.0, -10.0, 10.0).with_m_range(500.0, 600.0),
        ] {
            let (ids, skips) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(q_disjoint)),
            );
            assert!(ids.is_empty());
            assert_eq!(
                skips,
                vec![
                    (0, SkipReason::StatsPruned),
                    (1, SkipReason::StatsPruned),
                    (2, SkipReason::StatsPruned),
                ],
                "disjoint Y/Z/M query {q_disjoint:?} must still prune wrapped non-point GEOMETRY"
            );
        }
    }

    #[test]
    fn geography_seam_and_ulp_padding_keep_pruning_and_unpruned_identical() {
        let x_after_10 = 10.0_f64.next_up();
        let x_after_neg170 = (-170.0_f64).next_up();
        let rgs = vec![
            // RG 0: antimeridian seam points canonicalized to [-180, -180]
            RowGroupSpec {
                rows: vec![
                    (1, Some(wkb_point(&[-180.0, 0.0], 0, true))),
                    (2, Some(wkb_point(&[180.0, 0.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(-180.0, -180.0, 0.0, 0.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 1: seam points canonicalized to [170, 180]
            RowGroupSpec {
                rows: vec![
                    (3, Some(wkb_point(&[170.0, 0.0], 0, true))),
                    (4, Some(wkb_point(&[180.0, 0.0], 0, true))),
                    (5, Some(wkb_point(&[-180.0, 0.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(170.0, 180.0, 0.0, 0.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 2: 1-ULP under-covering non-wrapped bbox [-10, 10] holding x = next_up(10.0)
            RowGroupSpec {
                rows: vec![
                    (6, Some(wkb_point(&[-10.0, 0.0], 0, true))),
                    (7, Some(wkb_point(&[10.0, 0.0], 0, true))),
                    (8, Some(wkb_point(&[x_after_10, 0.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(-10.0, 10.0, 0.0, 0.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 3: 1-ULP under-covering wrapped bbox [170, -170] holding x = next_up(-170.0)
            RowGroupSpec {
                rows: vec![
                    (9, Some(wkb_point(&[170.0, 0.0], 0, true))),
                    (10, Some(wkb_point(&[-170.0, 0.0], 0, true))),
                    (11, Some(wkb_point(&[x_after_neg170, 0.0], 0, true))),
                ],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(170.0, -170.0, 0.0, 0.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
            // RG 4: single point at (0, 0) -> must still prune for [5e-10, 5e-10]
            RowGroupSpec {
                rows: vec![(12, Some(wkb_point(&[0.0, 0.0], 0, true)))],
                geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                    Some(BoundingBox::new(0.0, 0.0, 0.0, 0.0)),
                    Some(vec![1]),
                ))),
                drop_statistics: false,
                preserve_column_index: false,
            },
        ];

        let bytes = build_flat_geo_file(
            &rgs,
            Some(LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::SPHERICAL),
            )),
            false,
            false,
            false,
        );
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

        let cases = [
            (BoundingBox::new(179.0, 180.0, -1.0, 1.0), vec![1, 2, 4, 5]),
            (
                BoundingBox::new(-180.0, -179.0, -1.0, 1.0),
                vec![1, 2, 4, 5],
            ),
            (BoundingBox::new(x_after_10, 11.0, -1.0, 1.0), vec![8]),
            (
                BoundingBox::new(x_after_neg170, -169.0, -1.0, 1.0),
                vec![11],
            ),
            (BoundingBox::new(5e-10, 5e-10, 0.0, 0.0), vec![]),
        ];

        for (query, expected) in cases {
            let (pruned, _) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(query)),
            );
            let (unpruned, _) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(query))
                    .with_pruning(no_pruning()),
            );
            assert_eq!(pruned, expected, "pruned mismatch for {query:?}");
            assert_eq!(unpruned, expected, "unpruned mismatch for {query:?}");
        }

        // Verify RG 4 [0, 0] is actually pruned for [5e-10, 5e-10].
        assert_eq!(
            prune_row_groups_by_bbox(
                &file,
                "geom",
                &BoundingBox::new(5e-10, 5e-10, 0.0, 0.0),
                false
            )
            .unwrap(),
            vec![false, false, true, false, false]
        );
    }

    #[test]
    fn nullable_corrupt_or_contradictory_null_stats_never_drops_rows() {
        // Build a single-row OPTIONAL GEOMETRY file containing (42, POINT(1 2)).
        let base_rgs = vec![RowGroupSpec::auto(vec![(
            42,
            Some(wkb_point(&[1.0, 2.0], 0, true)),
        )])];
        let base_bytes = build_flat_geo_file(
            &base_rgs,
            Some(LogicalType::geometry(None)),
            false,
            false,
            false,
        );
        let base_footer = decode_footer(&base_bytes, &MetadataOptions::new()).unwrap();
        let base_schema = base_footer.schema().clone();
        let valid_geo =
            GeospatialStatistics::new(Some(BoundingBox::new(1.0, 1.0, 2.0, 2.0)), Some(vec![1]));

        let hit_q = BoundingBox::new(0.0, 5.0, 0.0, 5.0);
        let miss_q = BoundingBox::new(50.0, 60.0, 50.0, 60.0);

        // Case 1: null_count == num_values (1 == 1) while non-empty GeospatialStatistics is present.
        // Case 2: null_count > num_values (2 > 1) with GeospatialStatistics present.
        // Case 3: null_count > num_values (2 > 1) with GeospatialStatistics absent.
        let cases: &[(&str, u64, Option<GeospatialStatistics>)] = &[
            (
                "contradictory_all_null_with_geo",
                1,
                Some(valid_geo.clone()),
            ),
            ("null_count_exceeds_num_values_with_geo", 2, Some(valid_geo)),
            ("null_count_exceeds_num_values_no_geo", 2, None),
        ];

        for (label, corrupt_nulls, geo_stats) in cases {
            let bytes = rewrite_parquet_footer(&base_bytes, base_schema.clone(), |rgs| {
                let mut c = rgs[0].column_mut(1);
                c.set_geospatial_statistics(geo_stats.clone());
                c.set_statistics(Some(
                    par1_format::statistics::Statistics::new(None, None)
                        .with_null_count(Some(*corrupt_nulls)),
                ));
                c.set_column_index_offset(None);
                c.set_column_index_length(None);
            });

            let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
            assert_eq!(file.parquet_schema().column(1).max_def_level(), 1);

            // Low-level helper must fail closed for both hitting and disjoint queries.
            assert_eq!(
                prune_row_groups_by_bbox(&file, "geom", &hit_q, false).unwrap(),
                vec![true],
                "{label}: hit_q"
            );
            assert_eq!(
                prune_row_groups_by_bbox(&file, "geom", &miss_q, false).unwrap(),
                vec![true],
                "{label}: miss_q must not trust contradictory geo_stats"
            );

            // Scan filters must never drop row 42 or falsely match is_null.
            let (bbox_ids, bbox_skips) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").bbox_intersects(hit_q)),
            );
            assert_eq!(bbox_ids, vec![42], "{label}: bbox_intersects");
            assert!(bbox_skips.is_empty(), "{label}: {bbox_skips:?}");

            let (not_null_ids, not_null_skips) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").is_not_null()),
            );
            assert_eq!(not_null_ids, vec![42], "{label}: is_not_null");
            assert!(not_null_skips.is_empty(), "{label}: {not_null_skips:?}");

            let (null_ids, _) = read_ids(
                &file,
                &bytes,
                ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_filter(col("geom").is_null()),
            );
            assert!(null_ids.is_empty(), "{label}: is_null");

            // StatisticsConverter reports NULL for corrupt/contradictory null_count even when
            // missing_null_counts_as_zero is enabled.
            for missing_as_zero in [false, true] {
                let conv = StatisticsConverter::for_name(&file, "geom")
                    .unwrap()
                    .with_missing_null_counts_as_zero(missing_as_zero);
                let nc = conv.row_group_null_counts(&[0]).unwrap();
                assert_eq!(nc.len(), 1);
                assert!(
                    nc.mask().is_some_and(|m| !m.is_valid(0)),
                    "{label} (missing_as_zero={missing_as_zero}): expected NULL, got {nc:?}"
                );
            }
        }

        // Legitimate all-NULL OPTIONAL row group (no geo_stats) still prunes cleanly.
        let all_null_rgs = vec![RowGroupSpec::auto(vec![(1, None), (2, None)])];
        let all_null_bytes = build_flat_geo_file(
            &all_null_rgs,
            Some(LogicalType::geometry(None)),
            false,
            false,
            false,
        );
        let all_null_file = ParquetFile::open(&all_null_bytes, OpenOptions::default()).unwrap();
        assert_eq!(
            prune_row_groups_by_bbox(&all_null_file, "geom", &hit_q, false).unwrap(),
            vec![false]
        );
        assert_eq!(
            prune_row_groups_by_bbox(&all_null_file, "geom", &hit_q, true).unwrap(),
            vec![true]
        );
        let (ids, skips) = read_ids(
            &all_null_file,
            &all_null_bytes,
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(col("geom").bbox_intersects(hit_q)),
        );
        assert!(ids.is_empty());
        assert_eq!(skips, vec![(0, SkipReason::StatsPruned)]);
        let conv = StatisticsConverter::for_name(&all_null_file, "geom").unwrap();
        let nc = conv.row_group_null_counts(&[0]).unwrap();
        assert!(nc.mask().is_none_or(|m| m.is_valid(0)));
        assert_eq!(nc.as_scalar_slice::<u64>(), Some(&[2][..]));
    }

    #[test]
    fn manual_pruning_keeps_vertex_only_geodesic_linestring_row_group() {
        // Great-circle LINESTRING(-60 45, 60 45) reaches ~63.435° latitude even though its
        // vertices sit at 45°. If an external writer emits a vertex-only bbox (ymax = 45),
        // prune_row_groups_by_bbox and StatisticsConverter::row_group_bbox_may_intersect must
        // fail closed on the apex query [55, 65] instead of dropping the row group.
        let rgs = vec![RowGroupSpec {
            rows: vec![(
                1,
                Some(wkb_linestring(&[&[-60.0, 45.0], &[60.0, 45.0]], 0, true)),
            )],
            geo_stats: GeoStatsSpec::Custom(Some(GeospatialStatistics::new(
                Some(BoundingBox::new(-60.0, 60.0, 45.0, 45.0)),
                Some(vec![2]),
            ))),
            drop_statistics: false,
            preserve_column_index: false,
        }];
        let bytes = build_flat_geo_file(
            &rgs,
            Some(LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::SPHERICAL),
            )),
            false,
            false,
            false,
        );
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let apex_q = BoundingBox::new(-10.0, 10.0, 55.0, 65.0);
        assert_eq!(
            prune_row_groups_by_bbox(&file, "geom", &apex_q, false).unwrap(),
            vec![true]
        );
        assert_eq!(
            StatisticsConverter::for_name(&file, "geom")
                .unwrap()
                .row_group_bbox_may_intersect(&[0], &apex_q, false)
                .unwrap(),
            vec![true]
        );
    }
}
