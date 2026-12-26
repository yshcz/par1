//! Merges field metadata and determines which Arrow extensions to keep.
//!
//! A field can receive metadata from three sources, listed in order of
//! increasing priority.
//!
//! - The Arrow schema embedded in the Parquet file.
//! - Schema hints provided by the caller.
//! - The Parquet schema itself, which defines properties such as the field ID
//!   and whether a time is adjusted to UTC.
//!
//! An Arrow extension gives meaning to the underlying Arrow data type,
//! called its *storage type*. For example, a point extension might require
//! a struct with two fields, `x` and `y`. If a projection selects only `x`,
//! the reader drops the point extension because the struct no longer
//! contains both coordinates.
//!
//! The reader keeps an extension only if its declared storage type is
//! compatible with the output type after applying schema hints and options.
//! It checks compatibility again when projecting nested fields. The extension
//! name and its optional metadata always come from the same declaration.
//!
//! # What makes two storage types compatible?
//!
//! - **Primitives** must have the same Arrow representation. For example,
//!   [`IrType::Uuid`] and `IrType::FixedSizeBinary(16)` both map to Arrow's
//!   `FixedSizeBinary(16)`.
//! - **Dictionaries** must have matching key types and compatible value types.
//!   The reader ignores the `ordered` flag. Reading just the values drops
//!   any extension declared on the dictionary.
//! - **Structs** must have the same fields in the same order, with matching
//!   names and compatible types.
//! - **Lists** must have the same list kind and compatible element types.
//!   Fixed-size lists must also have the same length.
//! - **Maps** must have matching key and value field names, compatible key
//!   and value types, and the same `sorted` flag. Changing only `sorted`
//!   drops the map's extension but preserves any extension on its entries
//!   struct.
//!
//! Arrow and Parquet often use different names for list elements (`item`
//! or `element`) and map entries (`entries` or `key_value`). The reader
//! ignores these names. It also ignores nested nullability because
//! [`HintField`] does not record it.

use std::collections::BTreeMap;

use crate::schema::{ADJUSTED_TO_UTC_META_KEY, IrField, IrType};

use super::{HintField, HintType};

/// Arrow field metadata key identifying an extension type name.
pub const ARROW_EXTENSION_NAME_META_KEY: &str = "ARROW:extension:name";

/// Arrow field metadata key carrying an extension type's serialized payload.
pub const ARROW_EXTENSION_METADATA_META_KEY: &str = "ARROW:extension:metadata";

/// Whether each hint layer's declared Arrow storage type matches the final
/// resolved output type at a schema node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct HintCompat {
    pub(super) embedded: bool,
    pub(super) explicit: bool,
}

/// Whether `key` is one of Arrow's reserved extension metadata keys.
pub(super) fn is_extension_meta_key(key: &str) -> bool {
    key == ARROW_EXTENSION_NAME_META_KEY || key == ARROW_EXTENSION_METADATA_META_KEY
}

/// Removes Arrow extension name and payload keys from `metadata`, leaving all
/// other field metadata intact.
pub(super) fn strip_extension_metadata(metadata: &mut BTreeMap<String, String>) {
    metadata.remove(ARROW_EXTENSION_NAME_META_KEY);
    metadata.remove(ARROW_EXTENSION_METADATA_META_KEY);
}

/// Extracts a declared Arrow extension `(name, optional_payload)` from field
/// metadata. Empty names and orphan payloads without a name return `None`.
fn extract_extension(metadata: &BTreeMap<String, String>) -> Option<(&str, Option<&str>)> {
    let name = metadata
        .get(ARROW_EXTENSION_NAME_META_KEY)
        .map(String::as_str)
        .filter(|name| !name.is_empty())?;
    let payload = metadata
        .get(ARROW_EXTENSION_METADATA_META_KEY)
        .map(String::as_str);
    Some((name, payload))
}

/// Whether `metadata` declares a non-empty Arrow extension name.
pub(super) fn has_extension(metadata: &BTreeMap<String, String>) -> bool {
    extract_extension(metadata).is_some()
}

/// Whether two resolved leaf [`IrType`]s map to the same Arrow storage
/// `DataType`, normalizing `IrType::Uuid` with `FixedSizeBinary(16)`,
/// geospatial types with their matching plain binary layout, and ignoring
/// dictionary ordering flags.
pub(super) fn same_storage_type(mut a: &IrType, mut b: &IrType) -> bool {
    loop {
        match (a, b) {
            (IrType::Uuid, IrType::FixedSizeBinary(16))
            | (IrType::FixedSizeBinary(16), IrType::Uuid) => return true,
            (a, b) if a.binary_layout().is_some() && a.binary_layout() == b.binary_layout() => {
                return true;
            }
            (
                IrType::Dict {
                    key: k1, value: v1, ..
                },
                IrType::Dict {
                    key: k2, value: v2, ..
                },
            ) if k1 == k2 => {
                a = v1;
                b = v2;
            }
            _ => return a == b,
        }
    }
}

/// Whether a leaf hint's declared [`HintType`] matches the final resolved
/// [`IrType`] storage representation.
///
/// A dictionary hint that fell back to an unwrapped non-dictionary value type
/// (or had an unsupported dictionary key) returns `false` because the final
/// storage type is no longer the declared dictionary.
pub(super) fn declared_leaf_matches_final(mut declared: &HintType, mut final_ty: &IrType) -> bool {
    loop {
        match (declared, final_ty) {
            (HintType::Ir(decl), final_ty) => return same_storage_type(decl, final_ty),
            (
                HintType::Dict {
                    key: Some(decl_key),
                    value: decl_val,
                },
                IrType::Dict {
                    key: final_key,
                    value: final_val,
                    ..
                },
            ) if decl_key == final_key => {
                declared = decl_val;
                final_ty = final_val;
            }
            _ => return false,
        }
    }
}

/// Whether a list hint's declared container kind (and fixed length, if any)
/// matches the final resolved list [`IrType`].
pub(super) fn declared_list_kind_matches_final(declared: &HintType, final_ty: &IrType) -> bool {
    match (declared, final_ty) {
        (HintType::List(_), IrType::List(_))
        | (HintType::LargeList(_), IrType::LargeList(_))
        | (HintType::ListView(_), IrType::ListView(_))
        | (HintType::LargeListView(_), IrType::LargeListView(_)) => true,
        (HintType::FixedSizeList(_, decl_size), IrType::FixedSizeList(_, final_size)) => {
            u32::try_from(*decl_size).ok() == Some(*final_size)
        }
        _ => false,
    }
}

/// Combines general field metadata, atomic Arrow extension metadata validated
/// against `compat`, and authoritative Parquet metadata from `base`.
///
/// Extension selection follows three rules:
/// 1. If an accepted `explicit` hint declares an extension name, that
///    `(name, optional_payload)` pair is selected; omitting the payload never
///    inherits a lower-tier payload even when the name matches.
/// 2. Otherwise an accepted `embedded` hint's extension declaration is the
///    candidate; orphan `ARROW:extension:metadata` without a name is ignored.
/// 3. The selected declaration is emitted only when its layer's declared
///    storage matches the final output type (`compat`). An explicit
///    declaration invalidated by type options does not resurrect an embedded
///    extension.
pub(super) fn merge_field_metadata(
    base: &BTreeMap<String, String>,
    embedded: Option<&BTreeMap<String, String>>,
    explicit: Option<&BTreeMap<String, String>>,
    compat: HintCompat,
) -> BTreeMap<String, String> {
    if embedded.is_none() && explicit.is_none() {
        return base.clone();
    }

    let mut metadata = BTreeMap::new();

    if let Some(embedded_meta) = embedded {
        for (key, value) in embedded_meta {
            if !is_extension_meta_key(key) {
                metadata.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(explicit_meta) = explicit {
        for (key, value) in explicit_meta {
            if !is_extension_meta_key(key) {
                metadata.insert(key.clone(), value.clone());
            }
        }
    }

    let selected_ext = match explicit.and_then(extract_extension) {
        Some(ext) => compat.explicit.then_some(ext),
        None => embedded
            .and_then(extract_extension)
            .filter(|_| compat.embedded),
    };
    if let Some((name, payload)) = selected_ext {
        metadata.insert(ARROW_EXTENSION_NAME_META_KEY.to_owned(), name.to_owned());
        if let Some(payload) = payload {
            metadata.insert(
                ARROW_EXTENSION_METADATA_META_KEY.to_owned(),
                payload.to_owned(),
            );
        }
    }

    for (key, value) in base {
        // `ADJUSTED_TO_UTC_META_KEY` is reconciled against Parquet's
        // `isAdjustedToUTC` flag in `apply_hint_primitive`, preserving
        // compatible truthy hint spellings (such as `""`).
        if key == ADJUSTED_TO_UTC_META_KEY && metadata.contains_key(ADJUSTED_TO_UTC_META_KEY) {
            continue;
        }
        metadata.insert(key.clone(), value.clone());
    }

    metadata
}

/// Rebuilds `base` with finalized `data_type` and merged metadata validated
/// against `compat`.
pub(super) fn rebuild_field(
    base: &IrField,
    data_type: IrType,
    embedded: Option<&HintField>,
    explicit: Option<&HintField>,
    compat: HintCompat,
) -> IrField {
    let metadata = merge_field_metadata(
        base.metadata(),
        embedded.map(|hint| &hint.metadata),
        explicit.map(|hint| &hint.metadata),
        compat,
    );
    IrField::new(base.name(), data_type, base.is_nullable()).with_metadata(metadata)
}
