//! GeoArrow `geoarrow.wkb` extension metadata mapping and bounded RFC 8259
//! JSON parser/emitter.
//!
//! Translates Arrow fields carrying `ARROW:extension:name = "geoarrow.wkb"`
//! to and from [`GeospatialType`] without external JSON dependencies:
//!
//! - On **write** (Arrow -> IR -> Parquet): validates storage type
//!   (`Binary`, `LargeBinary`, `BinaryView`, including dictionary wrappers)
//!   and parses `ARROW:extension:metadata` with a strict depth-bounded
//!   RFC 8259 parser (`MAX_JSON_DEPTH = 20`). Missing, empty, `{}` or `null`
//!   `"crs"` maps to Parquet `"srid:0"`; case-insensitive `"OGC:CRS84"` and
//!   matching PROJJSON `id` objects normalize to omitted (`None`) Parquet
//!   CRS; other strings (including `"EPSG:4326"`) pass through verbatim and
//!   other PROJJSON objects are minified. `"edges"` omitted, `null`, or
//!   `"planar"` maps to `Geometry`; `"spherical"` maps to
//!   `Geography(crs, None)`; `"vincenty"`, `"thomas"`, `"andoyer"`, and
//!   `"karney"` map to the corresponding [`EdgeInterpolationAlgorithm`].
//! - On **read** (Parquet -> IR -> Arrow): validates the Parquet
//!   [`GeospatialType`] (erroring on unknown edge interpolation algorithm
//!   codes even when an embedded `ARROW:schema` is present) and preserves
//!   valid embedded `geoarrow.wkb` metadata verbatim only when it agrees with
//!   the Parquet logical type on geometry vs geography and edge interpolation
//!   algorithm. Otherwise synthesizes `geoarrow.wkb` extension metadata from
//!   the authoritative Parquet [`GeospatialType`] (omitted or empty CRS ->
//!   `"OGC:CRS84"`, case-insensitive `"srid:0"` -> omitted `"crs"`,
//!   `"projjson:<key>"` resolved via `FileMetaData.key_value_metadata` when
//!   key `<key>` holds a non-empty JSON object within depth 19, inline
//!   non-empty JSON object `{...}` within depth 19 -> minified raw JSON
//!   object, other strings including `"{}"` -> JSON-escaped string;
//!   `Geography` emits lowercase `"edges"`).
//!
//! CRS strings and PROJJSON objects are passed through as opaque metadata
//! without a bundled CRS registry (such as PROJ). Callers writing `GEOGRAPHY`
//! columns (non-planar `"edges"`) are responsible for supplying a geographic
//! CRS (`[-180, 180] × [-90, 90]`) per the Parquet specification.

use std::collections::HashMap;

use arrow_schema::{DataType as ArrowDataType, Metadata as ArrowMetadata};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::types::EdgeInterpolationAlgorithm;
use par1_ir::geospatial::GeospatialRef;
pub(crate) use par1_ir::geospatial::crs::PROJJSON_CRS_PREFIX;
use par1_ir::geospatial::crs::{
    DEFAULT_GEOARROW_CRS, UNKNOWN_PARQUET_CRS, lookup_kv, projjson_is_ogc_crs84,
};
use par1_ir::geospatial::json::{
    JsonValue, MAX_JSON_DEPTH, parse_json as parse_raw_json, write_json_object, write_json_string,
};
use par1_ir::schema::{GeospatialType, IrType};

/// Arrow field metadata key naming an extension type.
pub const ARROW_EXTENSION_NAME_KEY: &str = "ARROW:extension:name";

/// Arrow field metadata key carrying serialized extension metadata.
pub const ARROW_EXTENSION_METADATA_KEY: &str = "ARROW:extension:metadata";

/// GeoArrow extension type name for Well-Known Binary (WKB) geometries.
pub const GEOARROW_WKB_EXTENSION_NAME: &str = "geoarrow.wkb";

/// Extracts and validates a [`GeospatialType`] from field extension metadata
/// carrying `ARROW:extension:name = "geoarrow.wkb"`, if present.
///
/// Returns `Ok(None)` when `metadata` does not declare the `geoarrow.wkb`
/// extension type. Returns `InvalidInput` if the storage type is not binary
/// (`Binary`, `LargeBinary`, `BinaryView`, optionally wrapped in `Dict`) or
/// if `ARROW:extension:metadata` is invalid.
pub(crate) fn geospatial_from_arrow_metadata(
    field_name: &str,
    metadata: &ArrowMetadata,
    ir_type: &IrType,
) -> Result<Option<GeospatialType>> {
    let Some(ext_name) = metadata.get(ARROW_EXTENSION_NAME_KEY) else {
        return Ok(None);
    };
    if ext_name != GEOARROW_WKB_EXTENSION_NAME {
        return Ok(None);
    }

    if !ir_type.is_binary_storage() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Field '{field_name}' with extension type '{GEOARROW_WKB_EXTENSION_NAME}' requires \
             Binary, LargeBinary, or BinaryView storage, got {ir_type}",
        )));
    }

    let ext_meta = metadata
        .get(ARROW_EXTENSION_METADATA_KEY)
        .map(String::as_str);
    geospatial_from_geoarrow_metadata(ext_meta).map(Some)
}

/// Applies `geoarrow.wkb` extension metadata to an Arrow field built from a
/// geospatial IR field.
///
/// Always validates `geo` (rejecting unknown edge interpolation algorithm
/// codes). If `metadata` already carries `ARROW:extension:name = "geoarrow.wkb"`
/// with valid extension metadata that agrees with `geo` on planar vs geodesic
/// semantics and edge interpolation algorithm (e.g. from an embedded
/// `ARROW:schema` or caller requested schema), it is preserved verbatim.
/// Otherwise, `geoarrow.wkb` metadata is synthesized from the authoritative
/// `geo` (resolving `"projjson:<key>"` against `key_value_metadata` when
/// available).
pub(crate) fn apply_geoarrow_metadata(
    data_type: &ArrowDataType,
    metadata: &mut HashMap<String, String>,
    geo: GeospatialRef<'_>,
    key_value_metadata: Option<&[KeyValue]>,
) -> Result<()> {
    if !is_binary_arrow_type(data_type) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Geospatial field requires Binary, LargeBinary, or BinaryView Arrow storage, \
             got {data_type}"
        )));
    }

    let synthesized = geoarrow_metadata_from_geospatial_with_kv(geo, key_value_metadata)?;
    if metadata
        .get(ARROW_EXTENSION_NAME_KEY)
        .is_some_and(|name| name == GEOARROW_WKB_EXTENSION_NAME)
        && let Ok(embedded_geo) = geospatial_from_geoarrow_metadata(
            metadata
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
        )
        && let Ok(canonical_auth) = geospatial_from_geoarrow_metadata(Some(&synthesized))
        && par1_ir::geospatial::crs::geospatial_compatible(&canonical_auth, &embedded_geo, None)
    {
        return Ok(());
    }

    metadata.insert(
        ARROW_EXTENSION_NAME_KEY.to_owned(),
        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
    );
    metadata.insert(ARROW_EXTENSION_METADATA_KEY.to_owned(), synthesized);
    Ok(())
}

fn is_binary_arrow_type(mut ty: &ArrowDataType) -> bool {
    while let ArrowDataType::Dictionary(_, value) = ty {
        ty = value;
    }
    matches!(
        ty,
        ArrowDataType::Binary | ArrowDataType::LargeBinary | ArrowDataType::BinaryView
    )
}

/// Parses `ARROW:extension:metadata` for `geoarrow.wkb` into a Parquet
/// [`GeospatialType`].
pub(crate) fn geospatial_from_geoarrow_metadata(metadata: Option<&str>) -> Result<GeospatialType> {
    let Some(raw) = metadata else {
        return Ok(GeospatialType::geometry(Some(
            UNKNOWN_PARQUET_CRS.to_owned(),
        )));
    };
    if raw.is_empty() {
        return Ok(GeospatialType::geometry(Some(
            UNKNOWN_PARQUET_CRS.to_owned(),
        )));
    }

    let value = parse_json(raw, MAX_JSON_DEPTH)?;
    let JsonValue::Object(entries) = value else {
        return Err(ParquetError::invalid_input(
            "geoarrow.wkb extension metadata must be a JSON object",
        ));
    };

    let mut crs: Option<Option<String>> = None;
    let mut edges: Option<GeoArrowEdges> = None;

    for (key, val) in &entries {
        match key.as_str() {
            "crs" => {
                crs = Some(parse_geoarrow_crs(val)?);
            }
            "edges" => {
                edges = Some(parse_geoarrow_edges(val)?);
            }
            _ => {}
        }
    }

    let parquet_crs = crs.unwrap_or_else(|| Some(UNKNOWN_PARQUET_CRS.to_owned()));
    match edges.unwrap_or(GeoArrowEdges::Planar) {
        GeoArrowEdges::Planar => Ok(GeospatialType::geometry(parquet_crs)),
        GeoArrowEdges::Geography(alg) => Ok(GeospatialType::geography(parquet_crs, alg)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeoArrowEdges {
    Planar,
    Geography(Option<EdgeInterpolationAlgorithm>),
}

fn parse_geoarrow_crs(val: &JsonValue) -> Result<Option<String>> {
    match val {
        JsonValue::Null => Ok(Some(UNKNOWN_PARQUET_CRS.to_owned())),
        JsonValue::String(s) => {
            if s.is_empty() {
                Ok(Some(UNKNOWN_PARQUET_CRS.to_owned()))
            } else if s.eq_ignore_ascii_case(DEFAULT_GEOARROW_CRS) {
                Ok(None)
            } else {
                Ok(Some(s.clone()))
            }
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                return Ok(Some(UNKNOWN_PARQUET_CRS.to_owned()));
            }
            if projjson_is_ogc_crs84(entries) {
                return Ok(None);
            }
            let mut out = String::new();
            write_json_object(&mut out, entries);
            Ok(Some(out))
        }
        _ => Err(ParquetError::invalid_input(
            "geoarrow.wkb metadata field 'crs' must be a string, JSON object, or null",
        )),
    }
}

fn parse_geoarrow_edges(val: &JsonValue) -> Result<GeoArrowEdges> {
    match val {
        JsonValue::Null => Ok(GeoArrowEdges::Planar),
        JsonValue::String(s) => match s.as_str() {
            "planar" => Ok(GeoArrowEdges::Planar),
            "spherical" => Ok(GeoArrowEdges::Geography(None)),
            "vincenty" => Ok(GeoArrowEdges::Geography(Some(
                EdgeInterpolationAlgorithm::VINCENTY,
            ))),
            "thomas" => Ok(GeoArrowEdges::Geography(Some(
                EdgeInterpolationAlgorithm::THOMAS,
            ))),
            "andoyer" => Ok(GeoArrowEdges::Geography(Some(
                EdgeInterpolationAlgorithm::ANDOYER,
            ))),
            "karney" => Ok(GeoArrowEdges::Geography(Some(
                EdgeInterpolationAlgorithm::KARNEY,
            ))),
            other => Err(ParquetError::invalid_input_fmt(format_args!(
                "Unsupported geoarrow.wkb 'edges' value: {other:?}"
            ))),
        },
        _ => Err(ParquetError::invalid_input(
            "geoarrow.wkb metadata field 'edges' must be a string or null",
        )),
    }
}

fn write_crs_json_or_string(out: &mut String, raw: &str) {
    // Reserve 1 nesting level for the enclosing metadata object so
    // synthesized metadata stays within MAX_JSON_DEPTH on round-trip.
    // An empty `{}` is not valid PROJJSON and would map to unknown CRS
    // (`srid:0`) on write, so keep it as a JSON string.
    if let Ok(JsonValue::Object(entries)) = parse_json(raw, MAX_JSON_DEPTH - 1)
        && !entries.is_empty()
    {
        write_json_object(out, &entries);
    } else {
        write_json_string(out, raw);
    }
}

/// Synthesizes `ARROW:extension:metadata` JSON for `geoarrow.wkb` from a
/// Parquet [`GeospatialType`], resolving `"projjson:<key>"` references
/// against `key_value_metadata` when provided.
pub(crate) fn geoarrow_metadata_from_geospatial_with_kv(
    geo: GeospatialRef<'_>,
    key_value_metadata: Option<&[KeyValue]>,
) -> Result<String> {
    let edges: Option<&str> = match geo {
        GeospatialRef::Geometry(_) => None,
        GeospatialRef::Geography(geog) => Some(match geog.algorithm {
            None | Some(EdgeInterpolationAlgorithm::SPHERICAL) => "spherical",
            Some(EdgeInterpolationAlgorithm::VINCENTY) => "vincenty",
            Some(EdgeInterpolationAlgorithm::THOMAS) => "thomas",
            Some(EdgeInterpolationAlgorithm::ANDOYER) => "andoyer",
            Some(EdgeInterpolationAlgorithm::KARNEY) => "karney",
            Some(EdgeInterpolationAlgorithm::_Unknown(code)) => {
                return Err(ParquetError::general_fmt(format_args!(
                    "Unknown edge interpolation algorithm: {code}"
                )));
            }
        }),
    };

    let mut out = String::from("{");
    let mut has_field = false;

    match geo.crs() {
        None | Some("") => {
            out.push_str("\"crs\":");
            write_json_string(&mut out, DEFAULT_GEOARROW_CRS);
            has_field = true;
        }
        Some(crs) if crs.eq_ignore_ascii_case(UNKNOWN_PARQUET_CRS) => {}
        Some(crs) => {
            out.push_str("\"crs\":");
            if let Some(kv_key) = crs.strip_prefix(PROJJSON_CRS_PREFIX) {
                if !kv_key.is_empty()
                    && let Some(kv_val) = lookup_kv(key_value_metadata, kv_key)
                    && let Ok(JsonValue::Object(entries)) = parse_json(kv_val, MAX_JSON_DEPTH - 1)
                    && !entries.is_empty()
                {
                    write_json_object(&mut out, &entries);
                } else {
                    write_json_string(&mut out, crs);
                }
            } else {
                write_crs_json_or_string(&mut out, crs);
            }
            has_field = true;
        }
    }

    if let Some(edges) = edges {
        if has_field {
            out.push(',');
        }
        out.push_str("\"edges\":");
        write_json_string(&mut out, edges);
    }

    out.push('}');
    Ok(out)
}

#[cfg(test)]
pub(crate) fn geoarrow_metadata_from_geospatial(geo: &GeospatialType) -> Result<String> {
    geoarrow_metadata_from_geospatial_with_kv(geo.as_ref(), None)
}

fn parse_json(input: &str, max_depth: usize) -> Result<JsonValue> {
    parse_raw_json(input, max_depth).map_err(|msg| {
        ParquetError::invalid_input_fmt(format_args!("Invalid geoarrow.wkb JSON metadata: {msg}"))
    })
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;

    use super::*;

    #[test]
    fn write_crs_and_edges_matrix() {
        let cases: &[(&str, Option<&str>, GeospatialType)] = &[
            (
                "missing metadata",
                None,
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "empty metadata",
                Some(""),
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "empty object",
                Some("{}"),
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "null crs",
                Some(r#"{"crs":null}"#),
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "empty string crs",
                Some(r#"{"crs":""}"#),
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "empty object crs",
                Some(r#"{"crs":{}}"#),
                GeospatialType::geometry(Some("srid:0".to_owned())),
            ),
            (
                "OGC:CRS84 normalized",
                Some(r#"{"crs":"OGC:CRS84"}"#),
                GeospatialType::geometry(None),
            ),
            (
                "ogc:crs84 lowercase normalized",
                Some(r#"{"crs":"ogc:crs84"}"#),
                GeospatialType::geometry(None),
            ),
            (
                "Ogc:Crs84 mixed-case normalized",
                Some(r#"{"crs":"Ogc:Crs84"}"#),
                GeospatialType::geometry(None),
            ),
            (
                "EPSG:4326 preserved verbatim",
                Some(r#"{"crs":"EPSG:4326"}"#),
                GeospatialType::geometry(Some("EPSG:4326".to_owned())),
            ),
            (
                "PROJJSON OGC:CRS84 normalized",
                Some(r#"{"crs":{"type":"GeographicCRS","id":{"authority":"OGC","code":"CRS84"}}}"#),
                GeospatialType::geometry(None),
            ),
            (
                "PROJJSON ogc:crs84 case-insensitive normalized",
                Some(r#"{"crs":{"type":"GeographicCRS","id":{"authority":"ogc","code":"crs84"}}}"#),
                GeospatialType::geometry(None),
            ),
            (
                "PROJJSON EPSG:4326 string code preserved verbatim",
                Some(r#"{"crs":{"id":{"authority":"EPSG","code":"4326"}}}"#),
                GeospatialType::geometry(Some(
                    r#"{"id":{"authority":"EPSG","code":"4326"}}"#.to_owned(),
                )),
            ),
            (
                "PROJJSON EPSG:4326 int code preserved verbatim",
                Some(r#"{"crs":{"id":{"authority":"EPSG","code":4326}}}"#),
                GeospatialType::geometry(Some(
                    r#"{"id":{"authority":"EPSG","code":4326}}"#.to_owned(),
                )),
            ),
            (
                "string literal empty braces preserved verbatim",
                Some(r#"{"crs":"{}"}"#),
                GeospatialType::geometry(Some("{}".to_owned())),
            ),
            (
                "custom string CRS",
                Some(r#"{"crs":"EPSG:4267"}"#),
                GeospatialType::geometry(Some("EPSG:4267".to_owned())),
            ),
            (
                "srid CRS string",
                Some(r#"{"crs":"srid:5070"}"#),
                GeospatialType::geometry(Some("srid:5070".to_owned())),
            ),
            (
                "projjson reference string",
                Some(r#"{"crs":"projjson:my_crs"}"#),
                GeospatialType::geometry(Some("projjson:my_crs".to_owned())),
            ),
            (
                "inline PROJJSON minified",
                Some(
                    r#"{ "crs" : { "id" : { "authority" : "EPSG" , "code" : 3857 } , "name" : "WGS 84 / Pseudo-Mercator" } }"#,
                ),
                GeospatialType::geometry(Some(
                    r#"{"id":{"authority":"EPSG","code":3857},"name":"WGS 84 / Pseudo-Mercator"}"#
                        .to_owned(),
                )),
            ),
            (
                "escaped crs key and extra crs_type ignored",
                Some(r#"{"cr\u0073":"EPSG:3857","crs_type":"authority_code"}"#),
                GeospatialType::geometry(Some("EPSG:3857".to_owned())),
            ),
            (
                "planar edges maps to geometry",
                Some(r#"{"crs":"EPSG:3857","edges":"planar"}"#),
                GeospatialType::geometry(Some("EPSG:3857".to_owned())),
            ),
            (
                "null edges maps to geometry",
                Some(r#"{"crs":"EPSG:3857","edges":null}"#),
                GeospatialType::geometry(Some("EPSG:3857".to_owned())),
            ),
            (
                "spherical edges omitted algorithm",
                Some(r#"{"edges":"spherical"}"#),
                GeospatialType::geography(Some("srid:0".to_owned()), None),
            ),
            (
                "OGC:CRS84 + spherical",
                Some(r#"{"crs":"OGC:CRS84","edges":"spherical"}"#),
                GeospatialType::geography(None, None),
            ),
            (
                "vincenty edges",
                Some(r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#),
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::VINCENTY)),
            ),
            (
                "thomas edges",
                Some(r#"{"crs":"OGC:CRS84","edges":"thomas"}"#),
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::THOMAS)),
            ),
            (
                "andoyer edges",
                Some(r#"{"crs":"OGC:CRS84","edges":"andoyer"}"#),
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::ANDOYER)),
            ),
            (
                "karney edges",
                Some(r#"{"crs":"EPSG:4267","edges":"karney"}"#),
                GeospatialType::geography(
                    Some("EPSG:4267".to_owned()),
                    Some(EdgeInterpolationAlgorithm::KARNEY),
                ),
            ),
            (
                "PROJJSON + geography",
                Some(r#"{"crs":{"id":{"authority":"EPSG","code":4267}},"edges":"spherical"}"#),
                GeospatialType::geography(
                    Some(r#"{"id":{"authority":"EPSG","code":4267}}"#.to_owned()),
                    None,
                ),
            ),
        ];

        for (label, input, expected) in cases {
            let actual = geospatial_from_geoarrow_metadata(*input)
                .unwrap_or_else(|e| panic!("case {label} failed: {e}"));
            assert_eq!(&actual, expected, "case {label}");
        }
    }

    #[test]
    fn write_rejects_malformed_and_invalid_metadata() {
        let bad_cases = [
            "   ",
            "{",
            "[]",
            "\"EPSG:4326\"",
            "123",
            "null",
            "{} {}",
            r#"{"crs":"EPSG:3857",}"#,
            r#"{"crs":"EPSG:3857","unused":[1,2,]}"#,
            r#"{"crs":123}"#,
            r#"{"crs":true}"#,
            r#"{"crs":["EPSG:4326"]}"#,
            r#"{"edges":"SPHERICAL"}"#,
            r#"{"edges":"PLANAR"}"#,
            r#"{"edges":"geodesic"}"#,
            r#"{"edges":""}"#,
            r#"{"edges":123}"#,
            r#"{"edges":true}"#,
            r#"{"edges":{}}"#,
            r#"{"crs":"unterminated"#,
            "{\"crs\":\"line\nbreak\"}",
            r#"{"crs":"\uD83D"}"#,
            r#"{"crs":"\uDE00"}"#,
            r#"{"crs":"\uD83D\u0041"}"#,
            r#"{"crs":"\x20"}"#,
            r#"{"n":01}"#,
            r#"{"n":1.}"#,
            r#"{"n":1e}"#,
            r#"{"n":+1}"#,
        ];

        for raw in bad_cases {
            let err = geospatial_from_geoarrow_metadata(Some(raw))
                .expect_err(&format!("expected error for {raw:?}"));
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {raw:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn json_depth_limit_enforced_and_unicode_round_trips() {
        // Depth 20: outer object (1) + 19 nested objects inside "crs" = 20 total -> valid.
        let mut ok_json = String::from(r#"{"crs":"#);
        for _ in 0..19 {
            ok_json.push_str(r#"{"a":"#);
        }
        ok_json.push('1');
        for _ in 0..19 {
            ok_json.push('}');
        }
        ok_json.push('}');
        assert!(geospatial_from_geoarrow_metadata(Some(&ok_json)).is_ok());

        // Depth 21: outer object (1) + 20 nested objects inside "crs" = 21 total -> rejected.
        let mut too_deep = String::from(r#"{"crs":"#);
        for _ in 0..20 {
            too_deep.push_str(r#"{"a":"#);
        }
        too_deep.push('1');
        for _ in 0..20 {
            too_deep.push('}');
        }
        too_deep.push('}');
        let err = geospatial_from_geoarrow_metadata(Some(&too_deep)).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

        // Surrogate pair (\uD83C\uDF0D = U+1F30D EARTH GLOBE), escapes, control char \u0001.
        let unicode_in =
            r#"{"crs":{"name":"Earth \uD83C\uDF0D \"quoted\" \\ \b\f\n\r\t \u0001 \/ café"}}"#;
        let parsed = geospatial_from_geoarrow_metadata(Some(unicode_in)).unwrap();
        let crs = parsed.crs().expect("PROJJSON CRS");
        assert!(crs.contains("🌍"), "surrogate pair decoded: {crs}");
        assert!(crs.contains("café"), "UTF-8 preserved: {crs}");
        assert!(crs.contains("\\u0001"), "control char escaped: {crs}");
        assert!(crs.contains("\\\""), "quote escaped: {crs}");
        // Re-parsing emitted CRS succeeds and produces the same value.
        let round_tripped = geoarrow_metadata_from_geospatial(&parsed).unwrap();
        let reparsed = geospatial_from_geoarrow_metadata(Some(&round_tripped)).unwrap();
        assert_eq!(reparsed, parsed);
    }

    #[test]
    fn read_synthesis_crs_and_edges_matrix() {
        let cases: &[(GeospatialType, &str)] = &[
            (GeospatialType::geometry(None), r#"{"crs":"OGC:CRS84"}"#),
            (
                GeospatialType::geometry(Some(String::new())),
                r#"{"crs":"OGC:CRS84"}"#,
            ),
            (GeospatialType::geometry(Some("srid:0".to_owned())), "{}"),
            (GeospatialType::geometry(Some("SRID:0".to_owned())), "{}"),
            (GeospatialType::geometry(Some("SrId:0".to_owned())), "{}"),
            (
                GeospatialType::geometry(Some("EPSG:4267".to_owned())),
                r#"{"crs":"EPSG:4267"}"#,
            ),
            (
                GeospatialType::geometry(Some("EPSG:4326".to_owned())),
                r#"{"crs":"EPSG:4326"}"#,
            ),
            // Empty JSON object string `{}` is not valid PROJJSON; keep as a JSON string
            // so it round-trips verbatim instead of mutating to `srid:0`.
            (
                GeospatialType::geometry(Some("{}".to_owned())),
                r#"{"crs":"{}"}"#,
            ),
            (
                GeospatialType::geometry(Some("  {}  ".to_owned())),
                r#"{"crs":"  {}  "}"#,
            ),
            (
                GeospatialType::geometry(Some("srid:5070".to_owned())),
                r#"{"crs":"srid:5070"}"#,
            ),
            (
                GeospatialType::geometry(Some("projjson:epsg_5070".to_owned())),
                r#"{"crs":"projjson:epsg_5070"}"#,
            ),
            (
                GeospatialType::geometry(Some(
                    r#"{ "id": { "authority": "EPSG", "code": 4326 } }"#.to_owned(),
                )),
                r#"{"crs":{"id":{"authority":"EPSG","code":4326}}}"#,
            ),
            // Bare JSON primitives must stay quoted strings, not raw JSON primitives.
            (
                GeospatialType::geometry(Some("5070".to_owned())),
                r#"{"crs":"5070"}"#,
            ),
            (
                GeospatialType::geometry(Some("null".to_owned())),
                r#"{"crs":"null"}"#,
            ),
            (
                GeospatialType::geometry(Some("true".to_owned())),
                r#"{"crs":"true"}"#,
            ),
            (
                GeospatialType::geometry(Some("[1,2]".to_owned())),
                r#"{"crs":"[1,2]"}"#,
            ),
            // Malformed JSON CRS is safely escaped as a string.
            (
                GeospatialType::geometry(Some(r#"{"a":[1,2,]}"#.to_owned())),
                r#"{"crs":"{\"a\":[1,2,]}"}"#,
            ),
            // Geography algorithms.
            (
                GeospatialType::geography(None, None),
                r#"{"crs":"OGC:CRS84","edges":"spherical"}"#,
            ),
            (
                GeospatialType::geography(
                    Some(String::new()),
                    Some(EdgeInterpolationAlgorithm::SPHERICAL),
                ),
                r#"{"crs":"OGC:CRS84","edges":"spherical"}"#,
            ),
            (
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::VINCENTY)),
                r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#,
            ),
            (
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::THOMAS)),
                r#"{"crs":"OGC:CRS84","edges":"thomas"}"#,
            ),
            (
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::ANDOYER)),
                r#"{"crs":"OGC:CRS84","edges":"andoyer"}"#,
            ),
            (
                GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY)),
                r#"{"crs":"OGC:CRS84","edges":"karney"}"#,
            ),
            (
                GeospatialType::geography(Some("srid:0".to_owned()), None),
                r#"{"edges":"spherical"}"#,
            ),
            (
                GeospatialType::geography(Some("SRID:0".to_owned()), None),
                r#"{"edges":"spherical"}"#,
            ),
            (
                GeospatialType::geography(Some("EPSG:4267".to_owned()), None),
                r#"{"crs":"EPSG:4267","edges":"spherical"}"#,
            ),
            (
                GeospatialType::geography(
                    Some(r#"{"id":{"authority":"EPSG","code":4326}}"#.to_owned()),
                    None,
                ),
                r#"{"crs":{"id":{"authority":"EPSG","code":4326}},"edges":"spherical"}"#,
            ),
        ];

        for (geo, expected) in cases {
            let actual = geoarrow_metadata_from_geospatial(geo)
                .unwrap_or_else(|e| panic!("synthesis failed for {geo:?}: {e}"));
            assert_eq!(actual, *expected, "for {geo:?}");
        }

        // Deeply nested JSON object (> MAX_JSON_DEPTH - 1 inside outer {"crs":...})
        // in Parquet CRS falls back to an escaped string safely and still round-trips
        // within MAX_JSON_DEPTH.
        let mut deep_crs = String::new();
        for _ in 0..20 {
            deep_crs.push_str(r#"{"a":"#);
        }
        deep_crs.push('1');
        for _ in 0..20 {
            deep_crs.push('}');
        }
        let synth =
            geoarrow_metadata_from_geospatial(&GeospatialType::geometry(Some(deep_crs.clone())))
                .unwrap();
        let reparsed = parse_json(&synth, MAX_JSON_DEPTH).unwrap();
        assert_eq!(
            reparsed,
            JsonValue::Object(vec![("crs".to_owned(), JsonValue::String(deep_crs))])
        );
        assert!(geospatial_from_geoarrow_metadata(Some(&synth)).is_ok());

        // Depth 19 object fits inside {"crs": ...} at total depth 20 and stays a raw object.
        let mut max_ok_crs = String::new();
        for _ in 0..19 {
            max_ok_crs.push_str(r#"{"a":"#);
        }
        max_ok_crs.push('1');
        for _ in 0..19 {
            max_ok_crs.push('}');
        }
        let synth_ok =
            geoarrow_metadata_from_geospatial(&GeospatialType::geometry(Some(max_ok_crs.clone())))
                .unwrap();
        assert_eq!(synth_ok, format!(r#"{{"crs":{max_ok_crs}}}"#));
        assert!(geospatial_from_geoarrow_metadata(Some(&synth_ok)).is_ok());

        // Unknown algorithm code errors.
        let err = geoarrow_metadata_from_geospatial(&GeospatialType::geography(
            None,
            Some(EdgeInterpolationAlgorithm::_Unknown(99)),
        ))
        .unwrap_err();
        assert!(err.to_string().contains("99"), "{err}");
    }

    #[test]
    fn schema_storage_variants_nested_containers_and_invalid_storage() {
        use std::sync::Arc;

        use arrow_schema::{DataType, Field, Fields, Schema};
        use par1_format::types::{LogicalType, SortOrder};

        use crate::schema::{
            ArrowSchemaOptions, arrow_to_parquet_schema, parquet_to_arrow, schema_to_arrow,
        };
        use crate::schema_from_arrow;

        let geo_meta = |meta: Option<&str>| -> HashMap<String, String> {
            let mut m = HashMap::from([(
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            )]);
            if let Some(meta) = meta {
                m.insert(ARROW_EXTENSION_METADATA_KEY.to_owned(), meta.to_owned());
            }
            m
        };

        let geo_field = |name: &str, dt: DataType, nullable: bool, meta: Option<&str>| {
            Field::new(name, dt, nullable).with_metadata(geo_meta(meta))
        };

        let ree = |values_dt: DataType| {
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", values_dt, true)),
            )
        };

        let schema = Schema::new(vec![
            geo_field(
                "bin",
                DataType::Binary,
                true,
                Some(r#"{"crs":"OGC:CRS84"}"#),
            ),
            geo_field(
                "lbin",
                DataType::LargeBinary,
                false,
                Some(r#"{"crs":"EPSG:3857"}"#),
            ),
            geo_field("bview", DataType::BinaryView, true, None),
            geo_field(
                "dict_bin",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary)),
                true,
                Some(r#"{"crs":"OGC:CRS84","edges":"vincenty"}"#),
            ),
            geo_field(
                "dict_lbin",
                DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::LargeBinary)),
                true,
                Some(r#"{"edges":"spherical"}"#),
            ),
            geo_field(
                "dict_bview",
                DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::BinaryView)),
                false,
                Some(r#"{"crs":{"id":{"authority":"EPSG","code":3857}}}"#),
            ),
            geo_field(
                "ree_bin",
                ree(DataType::Binary),
                false,
                Some(r#"{"crs":"EPSG:4326","edges":"planar"}"#),
            ),
            geo_field(
                "ree_dict_bview",
                ree(DataType::Dictionary(
                    Box::new(DataType::Int32),
                    Box::new(DataType::BinaryView),
                )),
                false,
                Some(r#"{"crs":"srid:5070","edges":"karney"}"#),
            ),
            Field::new(
                "nested_struct",
                DataType::Struct(Fields::from(vec![geo_field(
                    "inner_geom",
                    DataType::LargeBinary,
                    true,
                    Some(r#"{"crs":"EPSG:3857"}"#),
                )])),
                true,
            ),
            Field::new(
                "list_geom",
                DataType::List(Arc::new(geo_field(
                    "item",
                    DataType::Binary,
                    true,
                    Some(r#"{"crs":"OGC:CRS84"}"#),
                ))),
                true,
            ),
            Field::new(
                "large_list_geom",
                DataType::LargeList(Arc::new(geo_field(
                    "item",
                    DataType::BinaryView,
                    true,
                    Some(r#"{"crs":"EPSG:4267","edges":"thomas"}"#),
                ))),
                true,
            ),
            Field::new(
                "fixed_list_geom",
                DataType::FixedSizeList(
                    Arc::new(geo_field(
                        "item",
                        DataType::Binary,
                        false,
                        Some(r#"{"edges":"andoyer"}"#),
                    )),
                    2,
                ),
                true,
            ),
            Field::new(
                "map_geom",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            geo_field("key", DataType::Binary, false, Some("{}")),
                            geo_field(
                                "value",
                                DataType::LargeBinary,
                                true,
                                Some(r#"{"crs":"EPSG:3857"}"#),
                            ),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            ),
        ]);

        let pq = arrow_to_parquet_schema(&schema, false, None).unwrap();
        let expected_logicals = [
            LogicalType::geometry(None),
            LogicalType::geometry(Some("EPSG:3857".to_owned())),
            LogicalType::geometry(Some("srid:0".to_owned())),
            LogicalType::geography(None, Some(EdgeInterpolationAlgorithm::VINCENTY)),
            LogicalType::geography(Some("srid:0".to_owned()), None),
            LogicalType::geometry(Some(
                r#"{"id":{"authority":"EPSG","code":3857}}"#.to_owned(),
            )),
            LogicalType::geometry(Some("EPSG:4326".to_owned())),
            LogicalType::geography(
                Some("srid:5070".to_owned()),
                Some(EdgeInterpolationAlgorithm::KARNEY),
            ),
            LogicalType::geometry(Some("EPSG:3857".to_owned())),
            LogicalType::geometry(None),
            LogicalType::geography(
                Some("EPSG:4267".to_owned()),
                Some(EdgeInterpolationAlgorithm::THOMAS),
            ),
            LogicalType::geography(
                Some("srid:0".to_owned()),
                Some(EdgeInterpolationAlgorithm::ANDOYER),
            ),
            LogicalType::geometry(Some("srid:0".to_owned())),
            LogicalType::geometry(Some("EPSG:3857".to_owned())),
        ];
        assert_eq!(pq.num_columns(), expected_logicals.len());
        for (idx, expected) in expected_logicals.iter().enumerate() {
            let col = pq.column(idx);
            assert_eq!(col.logical_type(), Some(expected), "leaf {idx}");
            assert_eq!(col.sort_order(), SortOrder::UNDEFINED, "leaf {idx}");
            assert_eq!(col.converted_type(), None, "leaf {idx}");
        }

        // Reading without embedded ARROW:schema synthesizes geoarrow.wkb on every leaf,
        // including inside Struct, List, and Map (both key and value).
        let read_mapping = parquet_to_arrow(&pq, None, &ArrowSchemaOptions::default()).unwrap();
        for leaf_idx in 0..pq.num_columns() {
            let field = read_mapping.field_for_leaf(leaf_idx).unwrap();
            assert_eq!(
                field
                    .metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .map(String::as_str),
                Some(GEOARROW_WKB_EXTENSION_NAME),
                "leaf {leaf_idx}"
            );
            assert!(
                field.metadata().contains_key(ARROW_EXTENSION_METADATA_KEY),
                "leaf {leaf_idx}"
            );
        }

        // Direct schema_from_arrow -> schema_to_arrow preserves absent ARROW:extension:metadata.
        let minimal = Schema::new(vec![geo_field("g", DataType::BinaryView, true, None)]);
        let ir = schema_from_arrow(&minimal).unwrap();
        assert_eq!(
            ir.field(0).unwrap().data_type().geospatial(),
            Some(GeospatialType::geometry(Some("srid:0".to_owned())))
        );
        let round_tripped = schema_to_arrow(&ir).unwrap();
        assert_eq!(round_tripped.as_ref(), &minimal);

        // Invalid storage types carrying geoarrow.wkb are rejected with InvalidInput.
        let invalid_types = [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::Int32,
            DataType::FixedSizeBinary(16),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Binary, true)])),
            DataType::List(Arc::new(Field::new("item", DataType::Binary, true))),
        ];
        for bad_dt in invalid_types {
            let bad_schema = Schema::new(vec![geo_field("bad", bad_dt.clone(), true, Some("{}"))]);
            let err_write = arrow_to_parquet_schema(&bad_schema, false, None).unwrap_err();
            assert!(
                matches!(err_write.kind(), ParquetErrorKind::InvalidInput(_)),
                "write expected InvalidInput for {bad_dt}, got {err_write:?}"
            );
            let err_strict = schema_from_arrow(&bad_schema).unwrap_err();
            assert!(
                matches!(err_strict.kind(), ParquetErrorKind::InvalidInput(_)),
                "strict expected InvalidInput for {bad_dt}, got {err_strict:?}"
            );
        }
    }

    #[test]
    fn schema_read_reconciliation_options_and_requested_schema() {
        use arrow_schema::{DataType, Field, Schema};
        use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
        use par1_format::types::{LogicalType, PhysicalType, Repetition};

        use crate::schema::{
            ArrowSchemaOptions, FieldMatching, parquet_to_arrow, parquet_to_arrow_requested,
        };

        let geom_col = PrimitiveType::builder("geom", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(7)
            .with_logical_type(LogicalType::geometry(Some("EPSG:3857".to_owned())))
            .build()
            .unwrap();
        let geog_col = PrimitiveType::builder("geog", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::KARNEY),
            ))
            .build()
            .unwrap();
        let plain_col = PrimitiveType::builder("plain", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let pq_schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![geom_col.into(), geog_col.into(), plain_col.into()])
                .build()
                .unwrap(),
        );

        // binary_as_string converts plain BYTE_ARRAY to Utf8 but leaves geospatial as Binary + geoarrow.wkb;
        // PARQUET:field_id is preserved alongside synthesized geoarrow.wkb metadata.
        let opts = ArrowSchemaOptions {
            binary_as_string: true,
            ..ArrowSchemaOptions::default()
        };
        let mapped = parquet_to_arrow(&pq_schema, None, &opts).unwrap();
        let f_geom = mapped.schema().field(0);
        assert_eq!(f_geom.data_type(), &DataType::Binary);
        assert_eq!(
            f_geom
                .metadata()
                .get("PARQUET:field_id")
                .map(String::as_str),
            Some("7")
        );
        assert_eq!(
            f_geom
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(GEOARROW_WKB_EXTENSION_NAME)
        );
        assert_eq!(
            f_geom
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"EPSG:3857"}"#)
        );
        let f_geog = mapped.schema().field(1);
        assert_eq!(f_geog.data_type(), &DataType::Binary);
        assert_eq!(
            f_geog
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)
        );
        assert_eq!(mapped.schema().field(2).data_type(), &DataType::Utf8);

        // force_view_types upgrades geospatial Binary to BinaryView while preserving geoarrow.wkb.
        let view_opts = ArrowSchemaOptions {
            force_view_types: true,
            ..ArrowSchemaOptions::default()
        };
        let viewed = parquet_to_arrow(&pq_schema, None, &view_opts).unwrap();
        assert_eq!(viewed.schema().field(0).data_type(), &DataType::BinaryView);
        assert_eq!(
            viewed
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(r#"{"crs":"EPSG:3857"}"#)
        );

        // parquet_to_arrow_requested: plain BinaryView keeps caller metadata without injecting geoarrow.wkb;
        // compatible geoarrow.wkb keeps caller metadata verbatim; conflicting geoarrow.wkb and Utf8* are rejected.
        let custom_meta = HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                GEOARROW_WKB_EXTENSION_NAME.to_owned(),
            ),
            (
                ARROW_EXTENSION_METADATA_KEY.to_owned(),
                r#"{"crs":"OGC:CRS84","edges":"karney","crs_type":"authority_code"}"#.to_owned(),
            ),
        ]);
        let requested = Schema::new(vec![
            Field::new("geom", DataType::BinaryView, true),
            Field::new("geog", DataType::LargeBinary, false).with_metadata(custom_meta.clone()),
        ]);
        let req_mapped =
            parquet_to_arrow_requested(&pq_schema, &requested, FieldMatching::Name).unwrap();
        assert_eq!(req_mapped.schema().as_ref(), &requested);

        // Conflicting geoarrow.wkb requested schemas are rejected with InvalidInput.
        let conflicting_requested = [
            // Planar geoarrow.wkb requested on Parquet GEOGRAPHY
            Schema::new(vec![
                Field::new("geog", DataType::LargeBinary, false).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84"}"#.to_owned(),
                    ),
                ])),
            ]),
            // Geodesic geoarrow.wkb requested on Parquet GEOMETRY
            Schema::new(vec![
                Field::new("geom", DataType::Binary, true).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"EPSG:3857","edges":"spherical"}"#.to_owned(),
                    ),
                ])),
            ]),
            // Mismatched algorithm (spherical requested on Parquet KARNEY)
            Schema::new(vec![
                Field::new("geog", DataType::Binary, false).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84","edges":"spherical"}"#.to_owned(),
                    ),
                ])),
            ]),
        ];
        for bad_geo_req in conflicting_requested {
            let err = parquet_to_arrow_requested(&pq_schema, &bad_geo_req, FieldMatching::Name)
                .unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput, got {err:?}"
            );
        }

        for bad_ty in [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        ] {
            let bad_req = Schema::new(vec![Field::new("geom", bad_ty, true)]);
            let err =
                parquet_to_arrow_requested(&pq_schema, &bad_req, FieldMatching::Name).unwrap_err();
            assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        }

        // Unknown Parquet EdgeInterpolationAlgorithm code fails schema read.
        let unknown_geog = PrimitiveType::builder("bad_geog", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::geography(
                None,
                Some(EdgeInterpolationAlgorithm::_Unknown(77)),
            ))
            .build()
            .unwrap();
        let bad_pq = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![unknown_geog.into()])
                .build()
                .unwrap(),
        );
        let err = parquet_to_arrow(&bad_pq, None, &ArrowSchemaOptions::default()).unwrap_err();
        assert!(err.to_string().contains("77"), "{err}");

        // Embedded ARROW:schema reconciliation (when `ipc` feature is enabled).
        #[cfg(feature = "ipc")]
        {
            use crate::schema::{arrow_to_parquet_schema, embed_arrow_schema};

            let rich_meta = HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (
                    ARROW_EXTENSION_METADATA_KEY.to_owned(),
                    r#"{"crs":{"type":"GeographicCRS","id":{"authority":"OGC","code":"CRS84"}},"crs_type":"projjson"}"#
                        .to_owned(),
                ),
            ]);
            let dict_meta = HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (
                    ARROW_EXTENSION_METADATA_KEY.to_owned(),
                    r#"{"crs":"EPSG:3857","custom":"keep"}"#.to_owned(),
                ),
            ]);
            let arrow_in = Schema::new(vec![
                Field::new("rich", DataType::LargeBinary, true).with_metadata(rich_meta.clone()),
                Field::new(
                    "dict_view",
                    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::BinaryView)),
                    true,
                )
                .with_dict_is_ordered(true)
                .with_metadata(dict_meta.clone()),
            ]);
            let pq_out = arrow_to_parquet_schema(&arrow_in, false, None).unwrap();
            let mut kvs = None;
            embed_arrow_schema(&arrow_in, &mut kvs);

            // With embedded schema enabled: storage types, dict ordering, and rich metadata preserved verbatim.
            let with_hint =
                parquet_to_arrow(&pq_out, kvs.as_deref(), &ArrowSchemaOptions::default()).unwrap();
            assert_eq!(with_hint.schema().as_ref(), &arrow_in);

            // With embedded schema disabled: falls back to Binary + synthesized Parquet metadata.
            let without_hint = parquet_to_arrow(
                &pq_out,
                kvs.as_deref(),
                &ArrowSchemaOptions {
                    use_embedded_arrow_schema: false,
                    ..ArrowSchemaOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                without_hint.schema().field(0).data_type(),
                &DataType::Binary
            );
            assert_eq!(
                without_hint
                    .schema()
                    .field(0)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"OGC:CRS84"}"#)
            );
            assert_eq!(
                without_hint.schema().field(1).data_type(),
                &DataType::Binary
            );
            assert_eq!(
                without_hint
                    .schema()
                    .field(1)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"EPSG:3857"}"#)
            );

            // Embedded schema with LargeBinary + custom non-geo metadata AND another field with
            // BinaryView + malformed geoarrow.wkb metadata against Parquet GEOMETRY columns.
            let mixed_embedded = Schema::new(vec![
                Field::new("geom", DataType::LargeBinary, true)
                    .with_metadata(HashMap::from([("custom".to_owned(), "yes".to_owned())])),
                Field::new("geog", DataType::BinaryView, false).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        "{malformed json".to_owned(),
                    ),
                ])),
                Field::new("plain", DataType::LargeBinary, true),
            ]);
            let mut mixed_kvs = None;
            embed_arrow_schema(&mixed_embedded, &mut mixed_kvs);
            let reconciled = parquet_to_arrow(
                &pq_schema,
                mixed_kvs.as_deref(),
                &ArrowSchemaOptions::default(),
            )
            .unwrap();
            let r0 = reconciled.schema().field(0);
            assert_eq!(r0.data_type(), &DataType::LargeBinary);
            assert_eq!(r0.metadata().get("custom").map(String::as_str), Some("yes"));
            assert_eq!(
                r0.metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .map(String::as_str),
                Some(GEOARROW_WKB_EXTENSION_NAME)
            );
            assert_eq!(
                r0.metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"EPSG:3857"}"#)
            );
            let r1 = reconciled.schema().field(1);
            assert_eq!(r1.data_type(), &DataType::BinaryView);
            assert_eq!(
                r1.metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)
            );

            // Embedded schema with conflicting geoarrow.wkb (geodesic on GEOMETRY, planar on GEOGRAPHY,
            // and mismatched algorithm) must NOT be trusted — synthesize from authoritative Parquet
            // LogicalType while keeping compatible Arrow storage types and non-extension metadata.
            let conflicting_embedded = Schema::new(vec![
                Field::new("geom", DataType::LargeBinary, true).with_metadata(HashMap::from([
                    ("keep_me".to_owned(), "yes".to_owned()),
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84","edges":"spherical"}"#.to_owned(),
                    ),
                ])),
                Field::new("geog", DataType::BinaryView, false).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84"}"#.to_owned(),
                    ),
                ])),
                Field::new("plain", DataType::Binary, true),
            ]);
            let mut conflict_kvs = None;
            embed_arrow_schema(&conflicting_embedded, &mut conflict_kvs);
            let reconciled_conflict = parquet_to_arrow(
                &pq_schema,
                conflict_kvs.as_deref(),
                &ArrowSchemaOptions::default(),
            )
            .unwrap();
            let c0 = reconciled_conflict.schema().field(0);
            assert_eq!(c0.data_type(), &DataType::LargeBinary);
            assert_eq!(
                c0.metadata().get("keep_me").map(String::as_str),
                Some("yes")
            );
            assert_eq!(
                c0.metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"EPSG:3857"}"#)
            );
            let c1 = reconciled_conflict.schema().field(1);
            assert_eq!(c1.data_type(), &DataType::BinaryView);
            assert_eq!(
                c1.metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)
            );

            // Mismatched geography algorithm (spherical embedded on KARNEY Parquet) also synthesizes.
            let wrong_alg_embedded = Schema::new(vec![
                Field::new("geom", DataType::Binary, true),
                Field::new("geog", DataType::LargeBinary, false).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84","edges":"spherical"}"#.to_owned(),
                    ),
                ])),
                Field::new("plain", DataType::Binary, true),
            ]);
            let mut wrong_alg_kvs = None;
            embed_arrow_schema(&wrong_alg_embedded, &mut wrong_alg_kvs);
            let reconciled_alg = parquet_to_arrow(
                &pq_schema,
                wrong_alg_kvs.as_deref(),
                &ArrowSchemaOptions::default(),
            )
            .unwrap();
            assert_eq!(
                reconciled_alg.schema().field(1).data_type(),
                &DataType::LargeBinary
            );
            assert_eq!(
                reconciled_alg
                    .schema()
                    .field(1)
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
                Some(r#"{"crs":"OGC:CRS84","edges":"karney"}"#)
            );

            // Unknown Parquet EdgeInterpolationAlgorithm MUST still error even when a valid
            // embedded ARROW:schema is present.
            let valid_geog_embedded = Schema::new(vec![
                Field::new("bad_geog", DataType::Binary, true).with_metadata(HashMap::from([
                    (
                        ARROW_EXTENSION_NAME_KEY.to_owned(),
                        GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                    ),
                    (
                        ARROW_EXTENSION_METADATA_KEY.to_owned(),
                        r#"{"crs":"OGC:CRS84","edges":"spherical"}"#.to_owned(),
                    ),
                ])),
            ]);
            let mut unk_kvs = None;
            embed_arrow_schema(&valid_geog_embedded, &mut unk_kvs);
            let err = parquet_to_arrow(&bad_pq, unk_kvs.as_deref(), &ArrowSchemaOptions::default())
                .unwrap_err();
            assert!(err.to_string().contains("77"), "{err}");
        }
    }

    #[test]
    fn ree_inner_values_geoarrow_metadata_and_crs_round_trip() {
        use std::sync::Arc;

        use arrow_schema::{DataType, Field, Schema};
        use par1_format::types::LogicalType;

        use crate::schema::arrow_to_parquet_schema;

        let geo_meta = |meta: &str| {
            HashMap::from([
                (
                    ARROW_EXTENSION_NAME_KEY.to_owned(),
                    GEOARROW_WKB_EXTENSION_NAME.to_owned(),
                ),
                (ARROW_EXTENSION_METADATA_KEY.to_owned(), meta.to_owned()),
            ])
        };
        let run_ends = || Arc::new(Field::new("run_ends", DataType::Int32, false));

        // 1. REE inner values carrying geoarrow.wkb (outer has no extension metadata).
        let ree_inner_geom = Field::new(
            "g_ree_inner",
            DataType::RunEndEncoded(
                run_ends(),
                Arc::new(
                    Field::new("values", DataType::Binary, true)
                        .with_metadata(geo_meta(r#"{"crs":"OGC:CRS84"}"#)),
                ),
            ),
            false,
        );
        // 2. Nested REE -> REE -> values with Geography + EPSG:4326 preserved.
        let ree_nested = Field::new(
            "g_ree_nested",
            DataType::RunEndEncoded(
                run_ends(),
                Arc::new(Field::new(
                    "values",
                    DataType::RunEndEncoded(
                        run_ends(),
                        Arc::new(
                            Field::new("values", DataType::LargeBinary, true)
                                .with_metadata(geo_meta(r#"{"crs":"EPSG:4326","edges":"karney"}"#)),
                        ),
                    ),
                    false,
                )),
            ),
            false,
        );
        // 3. Dictionary(_, RunEndEncoded(_, values with geoarrow.wkb)).
        let dict_ree_inner = Field::new(
            "g_dict_ree",
            DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::RunEndEncoded(
                    run_ends(),
                    Arc::new(
                        Field::new("values", DataType::BinaryView, true)
                            .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
                    ),
                )),
            ),
            true,
        );
        // 4. Both outer and inner carry geoarrow.wkb -> outer wins consistently.
        let ree_outer_precedence = Field::new(
            "g_ree_both",
            DataType::RunEndEncoded(
                run_ends(),
                Arc::new(
                    Field::new("values", DataType::Binary, true)
                        .with_metadata(geo_meta(r#"{"crs":"EPSG:3857"}"#)),
                ),
            ),
            false,
        )
        .with_metadata(geo_meta(r#"{"crs":"EPSG:4267","edges":"vincenty"}"#));

        let schema = Schema::new(vec![
            ree_inner_geom,
            ree_nested,
            dict_ree_inner,
            ree_outer_precedence,
        ]);
        let pq = arrow_to_parquet_schema(&schema, false, None).unwrap();
        assert_eq!(
            pq.column(0).logical_type(),
            Some(&LogicalType::geometry(None))
        );
        assert_eq!(
            pq.column(1).logical_type(),
            Some(&LogicalType::geography(
                Some("EPSG:4326".to_owned()),
                Some(EdgeInterpolationAlgorithm::KARNEY),
            ))
        );
        assert_eq!(
            pq.column(2).logical_type(),
            Some(&LogicalType::geometry(Some("EPSG:3857".to_owned())))
        );
        assert_eq!(
            pq.column(3).logical_type(),
            Some(&LogicalType::geography(
                Some("EPSG:4267".to_owned()),
                Some(EdgeInterpolationAlgorithm::VINCENTY),
            ))
        );

        // Invalid storage type inside REE inner values carrying geoarrow.wkb is rejected.
        let bad_ree = Schema::new(vec![Field::new(
            "bad_ree",
            DataType::RunEndEncoded(
                run_ends(),
                Arc::new(Field::new("values", DataType::Utf8, true).with_metadata(geo_meta("{}"))),
            ),
            false,
        )]);
        let err = arrow_to_parquet_schema(&bad_ree, false, None).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
        assert!(err.to_string().contains("bad_ree"), "{err}");

        // Round-trip check for `crs = Some("{}")` (must NOT mutate to `srid:0`).
        let orig = GeospatialType::geometry(Some("{}".to_owned()));
        let synth = geoarrow_metadata_from_geospatial(&orig).unwrap();
        assert_eq!(synth, r#"{"crs":"{}"}"#);
        let rt = geospatial_from_geoarrow_metadata(Some(&synth)).unwrap();
        assert_eq!(rt, orig);
    }

    #[test]
    fn projjson_key_value_resolution_and_fallbacks() {
        use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
        use par1_format::types::{LogicalType, PhysicalType, Repetition};

        use crate::schema::{ArrowSchemaOptions, parquet_to_arrow};

        let projjson_pretty = r#"{
            "type": "ProjectedCRS",
            "name": "WGS 84 / Pseudo-Mercator",
            "id": { "authority": "EPSG", "code": 3857 }
        }"#;
        let projjson_min = r#"{"type":"ProjectedCRS","name":"WGS 84 / Pseudo-Mercator","id":{"authority":"EPSG","code":3857}}"#;
        let projjson_alt = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4267}}"#;

        let kvs = vec![
            KeyValue::new("epsg_3857".to_owned(), projjson_alt.to_owned()),
            // Duplicate key: last non-None entry wins.
            KeyValue::new("epsg_3857".to_owned(), projjson_pretty.to_owned()),
            KeyValue::new("epsg_3857".to_owned(), None),
            KeyValue::new("prefixed_only".to_owned(), None),
            KeyValue::new(
                "projjson:prefixed_only".to_owned(),
                projjson_pretty.to_owned(),
            ),
            KeyValue::new("bad_json".to_owned(), "{not valid".to_owned()),
            KeyValue::new("empty_obj".to_owned(), "{}".to_owned()),
            KeyValue::new("array_val".to_owned(), "[1,2]".to_owned()),
            KeyValue::new(String::new(), projjson_pretty.to_owned()),
        ];

        // Over-depth PROJJSON in KV (> MAX_JSON_DEPTH - 1) falls back to literal string.
        let mut deep_json = String::new();
        for _ in 0..20 {
            deep_json.push_str(r#"{"a":"#);
        }
        deep_json.push('1');
        for _ in 0..20 {
            deep_json.push('}');
        }
        let mut kvs_with_deep = kvs;
        kvs_with_deep.push(KeyValue::new("too_deep".to_owned(), deep_json));

        let geom_ref = |crs: &str| GeospatialType::geometry(Some(crs.to_owned()));
        assert_eq!(
            geoarrow_metadata_from_geospatial_with_kv(
                geom_ref("projjson:epsg_3857").as_ref(),
                Some(&kvs_with_deep)
            )
            .unwrap(),
            format!(r#"{{"crs":{projjson_min}}}"#)
        );
        // Geography with projjson:<key> + explicit algorithm.
        assert_eq!(
            geoarrow_metadata_from_geospatial_with_kv(
                GeospatialType::geography(
                    Some("projjson:epsg_3857".to_owned()),
                    Some(EdgeInterpolationAlgorithm::KARNEY),
                )
                .as_ref(),
                Some(&kvs_with_deep),
            )
            .unwrap(),
            format!(r#"{{"crs":{projjson_min},"edges":"karney"}}"#)
        );
        // Strict Geospatial.md key lookup: "projjson:prefixed_only" looks up "prefixed_only", not "projjson:prefixed_only".
        for (crs, expected) in [
            (
                "projjson:prefixed_only",
                r#"{"crs":"projjson:prefixed_only"}"#,
            ),
            ("projjson:missing", r#"{"crs":"projjson:missing"}"#),
            ("projjson:bad_json", r#"{"crs":"projjson:bad_json"}"#),
            ("projjson:empty_obj", r#"{"crs":"projjson:empty_obj"}"#),
            ("projjson:array_val", r#"{"crs":"projjson:array_val"}"#),
            ("projjson:too_deep", r#"{"crs":"projjson:too_deep"}"#),
            ("projjson:", r#"{"crs":"projjson:"}"#),
        ] {
            assert_eq!(
                geoarrow_metadata_from_geospatial_with_kv(
                    geom_ref(crs).as_ref(),
                    Some(&kvs_with_deep),
                )
                .unwrap(),
                expected,
                "for {crs}"
            );
        }
        // Without file KV metadata, gracefully falls back to literal string.
        assert_eq!(
            geoarrow_metadata_from_geospatial_with_kv(
                geom_ref("projjson:epsg_3857").as_ref(),
                None,
            )
            .unwrap(),
            r#"{"crs":"projjson:epsg_3857"}"#
        );

        // End-to-end parquet_to_arrow + project_leaves / project_roots preserves resolved PROJJSON.
        let pq_schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    PrimitiveType::builder("id", PhysicalType::INT32)
                        .with_repetition(Repetition::REQUIRED)
                        .build()
                        .unwrap()
                        .into(),
                    PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                        .with_repetition(Repetition::OPTIONAL)
                        .with_logical_type(LogicalType::geometry(Some(
                            "projjson:epsg_3857".to_owned(),
                        )))
                        .build()
                        .unwrap()
                        .into(),
                ])
                .build()
                .unwrap(),
        );
        let mapped = parquet_to_arrow(
            &pq_schema,
            Some(&kvs_with_deep),
            &ArrowSchemaOptions::default(),
        )
        .unwrap();
        let expected_resolved = format!(r#"{{"crs":{projjson_min}}}"#);
        assert_eq!(
            mapped
                .schema()
                .field(1)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_resolved.as_str())
        );
        let projected_leaves = mapped.project_leaves(&[1]).unwrap();
        assert_eq!(
            projected_leaves
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_resolved.as_str())
        );
        let projected_roots = mapped.project_roots(&[1]).unwrap();
        assert_eq!(
            projected_roots
                .schema()
                .field(0)
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(expected_resolved.as_str())
        );
    }
}
