//! Canonical Parquet CRS comparison and `"projjson:<key>"` resolution.
//!
//! Shared across `par1-ir`, `par1-writer`, and `par1-arrow` so every crate
//! applies identical JSON depth limits, `"OGC:CRS84"` / `"EPSG:4326"` /
//! `"srid:0"` normalization, and `"projjson:<key>"` lookup semantics.

use par1_format::metadata::KeyValue;

use super::json::{JsonValue, MAX_JSON_DEPTH, parse_json, write_canonical_json_object};
use super::{GeospatialRef, GeospatialType};

/// Prefix for Parquet CRS references into `FileMetaData.key_value_metadata`.
pub const PROJJSON_CRS_PREFIX: &str = "projjson:";

/// Parquet sentinel CRS representing an unknown / unset GeoArrow CRS.
pub const UNKNOWN_PARQUET_CRS: &str = "srid:0";

/// Default Parquet geospatial CRS when omitted or empty.
pub const DEFAULT_GEOARROW_CRS: &str = "OGC:CRS84";

/// EPSG WGS 84 authority code, treated as equivalent to [`DEFAULT_GEOARROW_CRS`]
/// for CRS compatibility checks (matching Arrow/Parquet longitude-first axis order).
pub const EPSG_4326_CRS: &str = "EPSG:4326";

/// Canonicalized Parquet CRS representation used for equality comparisons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanonicalCrs {
    /// Omitted, empty, case-insensitive `"OGC:CRS84"`, or PROJJSON whose `id`
    /// identifies `OGC:CRS84`.
    Default,
    /// Case-insensitive `"EPSG:4326"` or PROJJSON whose `id` identifies
    /// `EPSG:4326`.
    Epsg4326,
    /// Case-insensitive `"srid:0"` (unknown / unset CRS).
    Unknown,
    /// Key-sorted, minified non-empty PROJJSON object within `MAX_JSON_DEPTH - 1`.
    ProjJson(String),
    /// Any other explicit CRS string verbatim (e.g. `"EPSG:3857"`, WKT2,
    /// `"{}"`, or an unresolved `"projjson:<key>"` reference).
    ///
    /// Unresolved `"projjson:<key>"` references fall back to verbatim `Opaque`
    /// comparison so identical unresolved references match one another (for
    /// example when round-tripping a file's own schema), while comparisons
    /// against distinct unresolved references, inline PROJJSON, or default CRS
    /// aliases fail unless metadata resolves the key.
    Opaque(String),
}

impl CanonicalCrs {
    /// Returns whether two canonicalized CRSs are compatible.
    ///
    /// `EPSG:4326` (authority string or PROJJSON) is treated as compatible with
    /// the Parquet default `OGC:CRS84` because Parquet always encodes
    /// coordinates in longitude/latitude (`X`/`Y`) order and reference Arrow
    /// writers omit `crs` when writing `EPSG:4326`.
    #[must_use]
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self == other
            || matches!(
                (self, other),
                (Self::Default, Self::Epsg4326) | (Self::Epsg4326, Self::Default)
            )
    }
}

/// Looks up the last non-null value for `key` in `key_value_metadata`.
#[must_use]
pub fn lookup_kv<'a>(key_value_metadata: Option<&'a [KeyValue]>, key: &str) -> Option<&'a str> {
    key_value_metadata?
        .iter()
        .rfind(|kv| kv.key() == key && kv.value().is_some())
        .and_then(KeyValue::value)
}

/// Extracts the `<key>` portion of a `"projjson:<key>"` CRS reference, or
/// returns `None` if `crs` is absent, does not carry that prefix, or has an
/// empty key.
#[must_use]
pub fn projjson_kv_key(crs: Option<&str>) -> Option<&str> {
    crs.and_then(|raw| raw.strip_prefix(PROJJSON_CRS_PREFIX))
        .filter(|key| !key.is_empty())
}

/// Canonicalizes a Parquet `crs` string, resolving `"projjson:<key>"` against
/// `key_value_metadata` when available.
#[must_use]
pub fn canonicalize_parquet_crs(
    crs: Option<&str>,
    key_value_metadata: Option<&[KeyValue]>,
) -> CanonicalCrs {
    canonicalize_parquet_crs_with_lookup(crs, |key| lookup_kv(key_value_metadata, key))
}

/// Canonicalizes a Parquet `crs` string, resolving `"projjson:<key>"` using
/// `lookup`.
///
/// When `lookup` does not provide a non-empty JSON object for `<key>`, the
/// reference remains [`CanonicalCrs::Opaque`] with the original `"projjson:<key>"`
/// string so identical unresolved references compare equal while differing
/// references, inline PROJJSON, and CRS aliases remain incompatible.
#[must_use]
pub fn canonicalize_parquet_crs_with_lookup<'a>(
    crs: Option<&str>,
    lookup: impl Fn(&str) -> Option<&'a str>,
) -> CanonicalCrs {
    let Some(raw) = crs else {
        return CanonicalCrs::Default;
    };
    if raw.is_empty() || raw.eq_ignore_ascii_case(DEFAULT_GEOARROW_CRS) {
        return CanonicalCrs::Default;
    }
    if raw.eq_ignore_ascii_case(EPSG_4326_CRS) {
        return CanonicalCrs::Epsg4326;
    }
    if raw.eq_ignore_ascii_case(UNKNOWN_PARQUET_CRS) {
        return CanonicalCrs::Unknown;
    }
    if let Some(kv_key) = projjson_kv_key(Some(raw))
        && let Some(kv_val) = lookup(kv_key)
        && let Ok(JsonValue::Object(entries)) = parse_json(kv_val, MAX_JSON_DEPTH - 1)
        && !entries.is_empty()
    {
        return canonicalize_projjson_entries(&entries);
    }
    if let Ok(JsonValue::Object(entries)) = parse_json(raw, MAX_JSON_DEPTH - 1)
        && !entries.is_empty()
    {
        return canonicalize_projjson_entries(&entries);
    }
    CanonicalCrs::Opaque(raw.to_owned())
}

fn canonicalize_projjson_entries(entries: &[(String, JsonValue)]) -> CanonicalCrs {
    if projjson_is_ogc_crs84(entries) {
        CanonicalCrs::Default
    } else if projjson_is_epsg_4326(entries) {
        CanonicalCrs::Epsg4326
    } else {
        let mut out = String::new();
        write_canonical_json_object(&mut out, entries);
        CanonicalCrs::ProjJson(out)
    }
}

/// Returns whether a Parquet column's `parquet_crs` and a caller-requested
/// `requested_crs` denote compatible CRSs (resolving `"projjson:<key>"`
/// references against `key_value_metadata` when available).
///
/// `EPSG:4326` (authority string or PROJJSON) is treated as compatible with the
/// Parquet default `OGC:CRS84` because Parquet always encodes coordinates in
/// longitude/latitude (`X`/`Y`) order and reference Arrow writers (`arrow-rs`,
/// Arrow C++) omit `crs` when writing `EPSG:4326`.
#[must_use]
pub fn crs_compatible(
    parquet_crs: Option<&str>,
    requested_crs: Option<&str>,
    key_value_metadata: Option<&[KeyValue]>,
) -> bool {
    let a = canonicalize_parquet_crs(parquet_crs, key_value_metadata);
    let b = canonicalize_parquet_crs(requested_crs, key_value_metadata);
    a.is_compatible_with(&b)
}

/// Returns whether two borrowed [`GeospatialRef`] values agree on planar vs.
/// geodesic semantics, edge interpolation algorithm (defaulting omitted
/// algorithms to `SPHERICAL`), and compatible CRS (resolving `"projjson:<key>"`
/// references against `key_value_metadata` when available).
#[must_use]
pub fn geospatial_ref_compatible(
    expected: GeospatialRef<'_>,
    candidate: GeospatialRef<'_>,
    key_value_metadata: Option<&[KeyValue]>,
) -> bool {
    let exp = expected.resolve(key_value_metadata);
    let cand = candidate.resolve(key_value_metadata);
    exp.is_compatible_with(&cand)
}

/// Returns whether two borrowed [`GeospatialRef`] values are compatible using a
/// custom `"projjson:<key>"` lookup closure.
#[must_use]
pub fn geospatial_ref_compatible_with_lookup<'a>(
    expected: GeospatialRef<'_>,
    candidate: GeospatialRef<'_>,
    lookup: impl Fn(&str) -> Option<&'a str>,
) -> bool {
    let exp = expected.resolve_with_lookup(&lookup);
    let cand = candidate.resolve_with_lookup(&lookup);
    exp.is_compatible_with(&cand)
}

/// Returns whether two [`GeospatialType`] annotations agree on planar vs
/// geodesic semantics, edge interpolation algorithm (defaulting omitted
/// algorithms to `SPHERICAL`), and compatible CRS (resolving `"projjson:<key>"`
/// references against `key_value_metadata` when available).
#[must_use]
pub fn geospatial_compatible(
    expected: &GeospatialType,
    candidate: &GeospatialType,
    key_value_metadata: Option<&[KeyValue]>,
) -> bool {
    geospatial_ref_compatible(expected.as_ref(), candidate.as_ref(), key_value_metadata)
}

/// Returns whether a parsed PROJJSON object's `"id"` member identifies
/// `OGC:CRS84` (case-insensitive).
#[must_use]
pub fn projjson_is_ogc_crs84(entries: &[(String, JsonValue)]) -> bool {
    let Some(JsonValue::Object(id_entries)) = entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "id").then_some(v))
    else {
        return false;
    };

    let authority = id_entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "authority").then_some(v));
    let code = id_entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "code").then_some(v));

    match (authority, code) {
        (Some(JsonValue::String(auth)), Some(JsonValue::String(code))) => {
            auth.eq_ignore_ascii_case("OGC") && code.eq_ignore_ascii_case("CRS84")
        }
        _ => false,
    }
}

fn projjson_is_epsg_4326(entries: &[(String, JsonValue)]) -> bool {
    let Some(JsonValue::Object(id_entries)) = entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "id").then_some(v))
    else {
        return false;
    };

    let authority = id_entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "authority").then_some(v));
    let code = id_entries
        .iter()
        .rev()
        .find_map(|(k, v)| (k == "code").then_some(v));

    match (authority, code) {
        (Some(JsonValue::String(auth)), Some(JsonValue::String(code))) => {
            auth.eq_ignore_ascii_case("EPSG") && code == "4326"
        }
        (Some(JsonValue::String(auth)), Some(JsonValue::Number(code))) => {
            auth.eq_ignore_ascii_case("EPSG") && code == "4326"
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use par1_format::types::EdgeInterpolationAlgorithm;

    use super::*;
    use crate::geospatial::GeospatialKind;

    #[test]
    fn canonicalize_crs_and_compatibility() {
        assert_eq!(canonicalize_parquet_crs(None, None), CanonicalCrs::Default);
        assert_eq!(
            canonicalize_parquet_crs(Some(""), None),
            CanonicalCrs::Default
        );
        assert_eq!(
            canonicalize_parquet_crs(Some("ogc:crs84"), None),
            CanonicalCrs::Default
        );
        assert_eq!(
            canonicalize_parquet_crs(
                Some(r#"{"type":"GeographicCRS","id":{"authority":"OGC","code":"CRS84"}}"#),
                None,
            ),
            CanonicalCrs::Default
        );
        assert_eq!(
            canonicalize_parquet_crs(Some("SRID:0"), None),
            CanonicalCrs::Unknown
        );
        assert_eq!(
            canonicalize_parquet_crs(Some("{}"), None),
            CanonicalCrs::Opaque("{}".to_owned())
        );

        let kv = vec![
            KeyValue::new(
                "my_crs".to_owned(),
                Some("{\n  \"type\": \"ProjectedCRS\", \"name\": \"Test\" \n}".to_owned()),
            ),
            KeyValue::new(
                "crs84_ref".to_owned(),
                Some(
                    r#"{"type":"GeographicCRS","id":{"authority":"ogc","code":"crs84"}}"#
                        .to_owned(),
                ),
            ),
            KeyValue::new("empty_obj".to_owned(), Some("{}".to_owned())),
        ];
        assert!(crs_compatible(
            Some("projjson:my_crs"),
            Some(r#"{"type":"ProjectedCRS","name":"Test"}"#),
            Some(&kv),
        ));
        assert!(crs_compatible(
            Some("projjson:my_crs"),
            Some("projjson:my_crs"),
            Some(&kv),
        ));
        assert!(crs_compatible(Some("projjson:crs84_ref"), None, Some(&kv)));
        assert!(!crs_compatible(
            Some("projjson:my_crs"),
            Some("EPSG:4326"),
            Some(&kv),
        ));
        assert_eq!(
            canonicalize_parquet_crs(Some("projjson:empty_obj"), Some(&kv)),
            CanonicalCrs::Opaque("projjson:empty_obj".to_owned())
        );
        assert!(!crs_compatible(Some("EPSG:3857"), Some("EPSG:4326"), None));
        assert!(!crs_compatible(None, Some("srid:0"), None));
        assert!(!crs_compatible(Some("EPSG:3857"), Some("srid:0"), None));

        // EPSG:4326 (string & PROJJSON int/string code) is compatible with OGC:CRS84 / omitted CRS.
        assert_eq!(
            canonicalize_parquet_crs(Some("epsg:4326"), None),
            CanonicalCrs::Epsg4326
        );
        assert_eq!(
            canonicalize_parquet_crs(
                Some(r#"{"id":{"code":4326,"authority":"EPSG"},"type":"GeographicCRS"}"#),
                None,
            ),
            CanonicalCrs::Epsg4326
        );
        assert_eq!(
            canonicalize_parquet_crs(Some(r#"{"id":{"authority":"epsg","code":"4326"}}"#), None),
            CanonicalCrs::Epsg4326
        );
        assert!(crs_compatible(None, Some("EPSG:4326"), None));
        assert!(crs_compatible(Some("OGC:CRS84"), Some("EPSG:4326"), None));
        assert!(crs_compatible(Some("EPSG:4326"), None, None));
        assert!(crs_compatible(
            None,
            Some(r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#),
            None,
        ));
        assert!(crs_compatible(
            Some("EPSG:4326"),
            Some(r#"{"id":{"code":"4326","authority":"EPSG"}}"#),
            None,
        ));
        assert!(!crs_compatible(Some("EPSG:4326"), Some("srid:0"), None));
        assert!(!crs_compatible(Some("EPSG:4326"), Some("{}"), None));

        // PROJJSON object key order and duplicate-key last-value-wins are normalized recursively,
        // while array element order stays significant.
        assert!(crs_compatible(
            Some(r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857},"arr":[1,2]}"#),
            Some(r#"{"arr":[1,2],"id":{"code":3857,"authority":"EPSG"},"type":"ProjectedCRS"}"#),
            None,
        ));
        assert!(crs_compatible(
            Some(r#"{"id":{"authority":"BAD","authority":"EPSG","code":3857}}"#),
            Some(r#"{"id":{"code":3857,"authority":"EPSG"}}"#),
            None,
        ));
        assert!(!crs_compatible(
            Some(r#"{"id":{"authority":"EPSG","code":3857},"arr":[1,2]}"#),
            Some(r#"{"id":{"authority":"EPSG","code":3857},"arr":[2,1]}"#),
            None,
        ));

        // geospatial_compatible enforces planar vs geodesic, algorithm, and CRS compatibility.
        assert!(geospatial_compatible(
            &GeospatialType::geometry(None),
            &GeospatialType::geometry(Some("EPSG:4326".to_owned())),
            None,
        ));
        assert!(geospatial_compatible(
            &GeospatialType::geography(None, None),
            &GeospatialType::geography(
                Some("EPSG:4326".to_owned()),
                Some(EdgeInterpolationAlgorithm::SPHERICAL),
            ),
            None,
        ));
        assert!(!geospatial_compatible(
            &GeospatialType::geometry(None),
            &GeospatialType::geography(None, None),
            None,
        ));
        assert!(!geospatial_compatible(
            &GeospatialType::geography(None, None),
            &GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::KARNEY)),
            None,
        ));
        assert!(!geospatial_compatible(
            &GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(99))),
            &GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(99))),
            None,
        ));

        // projjson_kv_key and ResolvedGeospatialType helpers.
        assert_eq!(projjson_kv_key(None), None);
        assert_eq!(projjson_kv_key(Some("EPSG:3857")), None);
        assert_eq!(projjson_kv_key(Some("projjson:")), None);
        assert_eq!(projjson_kv_key(Some("projjson:local")), Some("local"));

        let r_a = GeospatialType::geometry(Some("projjson:my_crs".to_owned())).resolve(Some(&kv));
        let r_b =
            GeospatialType::geometry(Some(r#"{"name":"Test","type":"ProjectedCRS"}"#.to_owned()))
                .resolve(None);
        let r_c = GeospatialType::geometry(Some("EPSG:4326".to_owned())).resolve(None);
        assert_eq!(r_a.kind(), GeospatialKind::Geometry);
        assert_eq!(r_a.algorithm(), None);
        assert!(r_a.is_compatible_with(&r_b));
        assert!(!r_a.is_compatible_with(&r_c));
        assert!(r_a.has_known_algorithm());

        let unknown =
            GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(99)))
                .resolve(None);
        assert_eq!(unknown.kind(), GeospatialKind::Geography);
        assert_eq!(
            unknown.algorithm(),
            Some(EdgeInterpolationAlgorithm::_Unknown(99))
        );
        assert!(!unknown.has_known_algorithm());

        // Unresolved `"projjson:<key>"` references fall back to `CanonicalCrs::Opaque`:
        // identical unresolved keys match, while distinct keys, inline PROJJSON, and
        // default OGC:CRS84 do not; supplying matching metadata resolves against inline PROJJSON.
        let inline_projjson = r#"{"name":"Test","type":"ProjectedCRS"}"#;
        let reordered_projjson = r#"{"type":"ProjectedCRS","name":"Test"}"#;
        assert_eq!(
            canonicalize_parquet_crs(Some("projjson:local"), None),
            CanonicalCrs::Opaque("projjson:local".to_owned()),
        );
        assert!(crs_compatible(
            Some("projjson:local"),
            Some("projjson:local"),
            None,
        ));
        assert!(geospatial_compatible(
            &GeospatialType::geometry(Some("projjson:local".to_owned())),
            &GeospatialType::geometry(Some("projjson:local".to_owned())),
            None,
        ));
        assert!(!crs_compatible(
            Some("projjson:alpha"),
            Some("projjson:beta"),
            None,
        ));
        assert!(!crs_compatible(
            Some("projjson:local"),
            Some(inline_projjson),
            None,
        ));
        assert!(!crs_compatible(Some("projjson:local"), None, None));
        assert!(crs_compatible(
            Some("projjson:my_crs"),
            Some(reordered_projjson),
            Some(&kv),
        ));
        assert!(crs_compatible(Some("EPSG:3857"), Some("EPSG:3857"), None,));
        assert!(!crs_compatible(Some("EPSG:3857"), Some("EPSG:32633"), None,));
    }
}
