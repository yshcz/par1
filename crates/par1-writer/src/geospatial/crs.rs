//! Frozen file-level CRS metadata snapshot for resolving `"projjson:<key>"`
//! references and rejecting duplicate metadata keys across writer paths.

use std::collections::HashMap;
use std::fmt;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::types::EdgeInterpolationAlgorithm;
use par1_ir::geospatial::crs::projjson_kv_key;
use par1_ir::geospatial::{GeospatialRef, ResolvedGeospatialType};

/// Frozen JSON-object entries and duplicate key names extracted from initial
/// file `key_value_metadata`.
///
/// Retains only unique entries whose value starts with `'{'` (never copying
/// `ARROW:schema` or unrelated non-JSON metadata) and records keys that
/// appeared more than once so every `"projjson:<key>"` lookup rejects
/// ambiguous duplicates consistently across declared geospatial columns and
/// plain binary encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CrsMetadata {
    json_entries: Box<[KeyValue]>,
    duplicate_keys: Box<[String]>,
}

impl CrsMetadata {
    /// Extracts unique JSON-object entries and duplicate key names from
    /// `initial_metadata`.
    ///
    /// Returns `None` when `initial_metadata` contains neither JSON-object
    /// values nor duplicate keys. Small metadata slices (up to 64 entries)
    /// perform duplicate detection inline without heap allocation; larger
    /// slices allocate a temporary hash map to keep scanning linear.
    #[must_use]
    pub(crate) fn from_metadata(initial_metadata: &[KeyValue]) -> Option<Self> {
        let duplicate_keys = collect_duplicate_keys(initial_metadata);
        let json_entries = collect_unique_json_entries(initial_metadata, &duplicate_keys);
        if duplicate_keys.is_empty() && json_entries.is_empty() {
            return None;
        }
        Some(Self {
            json_entries: json_entries.into_boxed_slice(),
            duplicate_keys: duplicate_keys.into_boxed_slice(),
        })
    }

    /// Frozen unique JSON-object entries used to expand `"projjson:<key>"`
    /// references, or `None` if no unique initial entry starts with `'{'`.
    #[inline]
    #[must_use]
    pub(crate) fn metadata(&self) -> Option<&[KeyValue]> {
        (!self.json_entries.is_empty()).then_some(self.json_entries.as_ref())
    }

    #[inline]
    fn has_duplicate_key(&self, key: &str) -> bool {
        self.duplicate_keys.iter().any(|dup| dup == key)
    }
}

/// Validates and resolves `geo` against optional frozen [`CrsMetadata`].
///
/// Rejects unknown edge interpolation algorithms and `"projjson:<key>"`
/// references to keys that appeared more than once in initial metadata
/// (because Parquet implementations disagree on first- vs. last-value lookup).
pub(crate) fn resolve_geospatial(
    metadata: Option<&CrsMetadata>,
    geo: GeospatialRef<'_>,
    label: impl fmt::Display,
) -> Result<ResolvedGeospatialType> {
    if let Some(EdgeInterpolationAlgorithm::_Unknown(code)) = geo.algorithm() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Unsupported edge interpolation algorithm ({code}) for geospatial {label}",
        )));
    }
    if let Some(meta) = metadata
        && let Some(key) = projjson_kv_key(geo.crs())
        && meta.has_duplicate_key(key)
    {
        return Err(duplicate_crs_key_err(key));
    }
    Ok(geo.resolve(metadata.and_then(CrsMetadata::metadata)))
}

fn duplicate_crs_key_err(key: &str) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Duplicate key-value metadata entries for geospatial CRS key '{key}' referenced by 'projjson:{key}'",
    ))
}

fn is_json_object_value(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        v.trim_start_matches([' ', '\t', '\n', '\r'])
            .starts_with('{')
    })
}

fn collect_duplicate_keys(metadata: &[KeyValue]) -> Vec<String> {
    let mut dups = Vec::new();
    if metadata.len() < 2 {
        return dups;
    }
    if metadata.len() <= 64 {
        for i in 0..metadata.len() {
            let key = metadata[i].key();
            if metadata[i + 1..].iter().any(|kv| kv.key() == key)
                && !dups.iter().any(|existing: &String| existing == key)
            {
                dups.push(key.to_owned());
            }
        }
    } else {
        let mut counts = HashMap::<&str, u8>::with_capacity(metadata.len());
        for kv in metadata {
            let count = counts.entry(kv.key()).or_insert(0);
            *count = count.saturating_add(1);
            if *count == 2 {
                dups.push(kv.key().to_owned());
            }
        }
    }
    dups
}

fn collect_unique_json_entries(metadata: &[KeyValue], duplicate_keys: &[String]) -> Vec<KeyValue> {
    let mut entries = Vec::new();
    for kv in metadata {
        if is_json_object_value(kv.value()) && !duplicate_keys.iter().any(|dup| dup == kv.key()) {
            entries.push(kv.clone());
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;
    use par1_ir::geospatial::GeospatialType;

    use super::*;

    #[test]
    fn crs_metadata_filters_non_json_and_tracks_duplicates() {
        // Unique non-JSON entries produce None without copying.
        assert!(
            CrsMetadata::from_metadata(&[
                KeyValue::new("ARROW:schema".to_owned(), Some("/////w==".to_owned())),
                KeyValue::new("big".to_owned(), Some("plain text".to_owned())),
                KeyValue::new("empty".to_owned(), None),
            ])
            .is_none()
        );

        // Duplicate keys are tracked and excluded from json_entries while unique
        // JSON objects are preserved and non-JSON entries are skipped.
        let dup_kv = [
            KeyValue::new("local".to_owned(), Some(r#"{"a":1}"#.to_owned())),
            KeyValue::new("local".to_owned(), Some(r#"{"a":2}"#.to_owned())),
            KeyValue::new("ARROW:schema".to_owned(), Some("/////w==".to_owned())),
            KeyValue::new(
                "ok".to_owned(),
                Some(" \n\t {\"type\":\"ProjectedCRS\",\"name\":\"Test\"}".to_owned()),
            ),
        ];
        let meta = CrsMetadata::from_metadata(&dup_kv).unwrap();
        let entries = meta.metadata().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].key(), "ok");

        let err = resolve_geospatial(
            Some(&meta),
            GeospatialType::geometry(Some("projjson:local".to_owned())).as_ref(),
            "column 'g'",
        )
        .unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

        let resolved = resolve_geospatial(
            Some(&meta),
            GeospatialType::geometry(Some("projjson:ok".to_owned())).as_ref(),
            "column 'g'",
        )
        .unwrap();
        let expected =
            GeospatialType::geometry(Some(r#"{"name":"Test","type":"ProjectedCRS"}"#.to_owned()))
                .resolve(None);
        assert!(resolved.is_compatible_with(&expected));

        // Non-JSON duplicate keys are also rejected consistently without any JSON entry.
        let non_json_dups = [
            KeyValue::new("local".to_owned(), Some("first".to_owned())),
            KeyValue::new("local".to_owned(), Some("second".to_owned())),
        ];
        let meta = CrsMetadata::from_metadata(&non_json_dups).unwrap();
        assert!(meta.metadata().is_none());
        assert!(
            resolve_geospatial(
                Some(&meta),
                GeospatialType::geometry(Some("projjson:local".to_owned())).as_ref(),
                "column 'g'",
            )
            .is_err()
        );

        // Unknown edge interpolation algorithms are rejected whether metadata is present or not.
        let unknown =
            GeospatialType::geography(None, Some(EdgeInterpolationAlgorithm::_Unknown(99)));
        assert!(resolve_geospatial(None, unknown.as_ref(), "column 'g'").is_err());
        assert!(resolve_geospatial(Some(&meta), unknown.as_ref(), "column 'g'").is_err());

        // Metadata slices above the 64-entry inline threshold detect duplicates via HashMap.
        let mut large: Vec<KeyValue> = (0..70)
            .map(|i| KeyValue::new(format!("k{i}"), Some(format!("v{i}"))))
            .collect();
        assert!(CrsMetadata::from_metadata(&large).is_none());
        large.push(KeyValue::new("k42".to_owned(), Some("dup".to_owned())));
        let large_meta = CrsMetadata::from_metadata(&large).unwrap();
        assert!(large_meta.metadata().is_none());
        assert!(
            resolve_geospatial(
                Some(&large_meta),
                GeospatialType::geometry(Some("projjson:k42".to_owned())).as_ref(),
                "column 'g'",
            )
            .is_err()
        );
    }
}
