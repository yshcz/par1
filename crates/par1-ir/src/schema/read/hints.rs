//! Determines how to read Parquet fields using schema hints and read options.
//!
//! The reader matches two kinds of hints at the root of the schema and
//! within each nested struct.
//!
//! - **Embedded hints** come from the Arrow schema stored in the Parquet
//!   file. The field count, names, and order must match exactly.
//! - **Explicit hints** come from the caller. The reader matches fields
//!   by unique name, so the caller can omit, add, or reorder fields in
//!   the hint.
//!
//! For each field, the reader prefers a compatible explicit hint, then a
//! compatible embedded hint. If neither applies, it uses the default type
//! for that Parquet field.
//!
//! Finally, [`ReadSchemaOptions`] can override the inferred types. For
//! example, `force_view_types` turns `Utf8` into `Utf8View`.
//!
//! The reader preserves the Parquet field structure and each field's
//! definition and repetition levels throughout.

use std::collections::HashMap;
use std::sync::Arc;

use crate::schema::{ADJUSTED_TO_UTC_META_KEY, IrMap, IrType, time_adjusted_to_utc};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::PhysicalType;

use super::column_descriptor;
use super::metadata::{
    HintCompat, declared_leaf_matches_final, declared_list_kind_matches_final, has_extension,
    merge_field_metadata, rebuild_field,
};
use super::primitive::{
    binary_as_string, hinted_type, is_unannotated_binary, lossy, time_utc_flag, view_type,
};
use super::{HintField, HintType, ParquetField, ParquetFieldKind, ReadSchemaOptions};

/// Parquet leaf descriptors and inference options for [`apply_hints`].
pub(super) struct HintContext<'a> {
    pub(super) columns: &'a [Arc<ColumnDescriptor>],
    pub(super) options: &'a ReadSchemaOptions,
}

impl HintContext<'_> {
    fn column(&self, leaf: usize) -> Result<&ColumnDescriptor> {
        column_descriptor(self.columns, leaf)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HintMatching {
    Exact,
    ByName,
}

#[derive(Clone, Copy)]
enum NameEntry<'a> {
    /// Seen once in hints, not yet seen in Parquet nodes.
    Hint(&'a HintField),
    /// Seen once in hints and once in Parquet nodes.
    Matched(&'a HintField),
    /// Repeated in hints or in Parquet nodes.
    Ambiguous,
}

enum HintLookup<'a> {
    None,
    Positional(&'a [HintField]),
    ByName(HashMap<&'a str, NameEntry<'a>>),
}

impl<'a> HintLookup<'a> {
    fn new(nodes: &[ParquetField], hints: Option<&'a [HintField]>, matching: HintMatching) -> Self {
        let Some(hints) = hints else {
            return Self::None;
        };
        if nodes.is_empty() || hints.is_empty() {
            return Self::None;
        }
        match matching {
            HintMatching::Exact => {
                if same_names(nodes, hints) {
                    Self::Positional(hints)
                } else {
                    Self::None
                }
            }
            HintMatching::ByName => {
                if same_names(nodes, hints) && has_unique_hint_names(hints) {
                    return Self::Positional(hints);
                }
                let mut map: HashMap<&'a str, NameEntry<'a>> = HashMap::with_capacity(hints.len());
                for hint in hints {
                    if matches!(hint.data_type, HintType::Excluded) {
                        continue;
                    }
                    map.entry(hint.name.as_str())
                        .and_modify(|entry| *entry = NameEntry::Ambiguous)
                        .or_insert(NameEntry::Hint(hint));
                }
                for node in nodes {
                    if let Some(entry) = map.get_mut(node.field().name()) {
                        *entry = match *entry {
                            NameEntry::Hint(hint) => NameEntry::Matched(hint),
                            NameEntry::Matched(_) | NameEntry::Ambiguous => NameEntry::Ambiguous,
                        };
                    }
                }
                Self::ByName(map)
            }
        }
    }

    fn get(&self, index: usize, name: &str) -> Option<&'a HintField> {
        match self {
            Self::None => None,
            Self::Positional(hints) => hints.get(index),
            Self::ByName(map) => match map.get(name) {
                Some(NameEntry::Matched(hint)) => Some(*hint),
                _ => None,
            },
        }
    }
}

/// Whether `hints` name `nodes` one by one, in order, with no excluded
/// source-only placeholders.
fn same_names(nodes: &[ParquetField], hints: &[HintField]) -> bool {
    nodes.len() == hints.len()
        && nodes.iter().zip(hints.iter()).all(|(node, hint)| {
            !matches!(hint.data_type, HintType::Excluded) && node.field().name() == hint.name
        })
}

/// Zero-allocation uniqueness check for the `ByName` positional fast path on
/// small schemas; larger schemas fall through to the `HashMap` lookup.
fn has_unique_hint_names(hints: &[HintField]) -> bool {
    if hints.len() > 16 {
        return false;
    }
    for (i, field) in hints.iter().enumerate() {
        if hints[i + 1..].iter().any(|other| other.name == field.name) {
            return false;
        }
    }
    true
}

fn resolve_leaf_hint_checked(
    default: &IrType,
    physical: PhysicalType,
    unannotated_binary: bool,
    mut hint: &HintType,
    dict_is_ordered: Option<bool>,
) -> Option<IrType> {
    loop {
        match hint {
            HintType::Ir(ty) => {
                let mut resolved = hinted_type(default, physical, unannotated_binary, ty)?;
                if let Some(ord) = dict_is_ordered
                    && let IrType::Dict { ordered: flag, .. } = &mut resolved
                {
                    *flag = ord;
                }
                return Some(resolved);
            }
            HintType::Dict { key, value } => {
                if let Some(key) = key
                    && let HintType::Ir(val_ty) = value.as_ref()
                {
                    let candidate = IrType::Dict {
                        key: *key,
                        value: Box::new(val_ty.clone()),
                        ordered: dict_is_ordered.unwrap_or(false),
                    };
                    if let Some(resolved) =
                        hinted_type(default, physical, unannotated_binary, &candidate)
                    {
                        return Some(resolved);
                    }
                }
                hint = value;
            }
            _ => return None,
        }
    }
}

fn match_list_hint(hint: Option<&HintField>) -> (Option<&HintField>, Option<&HintField>) {
    match hint.map(|h| (h, &h.data_type)) {
        Some((
            hint,
            HintType::List(e)
            | HintType::LargeList(e)
            | HintType::ListView(e)
            | HintType::LargeListView(e),
        )) => (Some(hint), Some(e.as_ref())),
        Some((hint, HintType::FixedSizeList(e, size))) if *size >= 0 => {
            (Some(hint), Some(e.as_ref()))
        }
        _ => (None, None),
    }
}

struct MatchedMapHint<'a> {
    field: &'a HintField,
    entries: &'a HintField,
    sorted: bool,
    key: &'a HintField,
    value: &'a HintField,
}

fn match_map_hint(hint: Option<&HintField>) -> Option<MatchedMapHint<'_>> {
    let field = hint?;
    let HintType::Map(entries, sorted) = &field.data_type else {
        return None;
    };
    let HintType::Struct(kv) = &entries.data_type else {
        return None;
    };
    let [key, value] = kv.as_slice() else {
        return None;
    };
    Some(MatchedMapHint {
        field,
        entries: entries.as_ref(),
        sorted: *sorted,
        key,
        value,
    })
}

/// Chooses a compatible hint for each field, preferring the caller's hint,
/// then applies [`ReadSchemaOptions`] to the inferred types.
pub(super) fn apply_hints(
    nodes: &[ParquetField],
    embedded: Option<&[HintField]>,
    explicit: Option<&[HintField]>,
    context: &HintContext<'_>,
) -> Result<Vec<ParquetField>> {
    let embedded = HintLookup::new(nodes, embedded, HintMatching::Exact);
    let explicit = HintLookup::new(nodes, explicit, HintMatching::ByName);
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let name = node.field().name();
            apply_hint(node, embedded.get(i, name), explicit.get(i, name), context)
        })
        .collect()
}

fn strip_geospatial(mut ty: IrType) -> IrType {
    let mut cur = &mut ty;
    while let IrType::Dict { value, .. } = cur {
        cur = value;
    }
    if let Some(layout) = cur.binary_layout() {
        *cur = layout.to_plain_ir_type();
    }
    ty
}

/// Applies layered `embedded` and `explicit` hints to a primitive leaf.
///
/// An incompatible or unsupported hint is ignored completely (both type and
/// metadata) so a lower-precedence hint or the default mapping stays intact.
fn apply_hint_primitive(
    node: &ParquetField,
    leaf: usize,
    embedded: Option<&HintField>,
    explicit: Option<&HintField>,
    context: &HintContext<'_>,
) -> Result<(ParquetField, HintCompat)> {
    let base = node.field();
    let primitive = context.column(leaf)?.primitive();
    let physical = primitive.physical_type();
    let unannotated_binary = is_unannotated_binary(primitive);
    let options = context.options;

    let embedded_ty = embedded.and_then(|hint| {
        let ty = resolve_leaf_hint_checked(
            base.data_type(),
            physical,
            unannotated_binary,
            &hint.data_type,
            hint.dict_is_ordered,
        )?;
        // Dropping an unsupported dictionary wrapper discards any extension
        // declared on the dictionary field for unannotated BYTE_ARRAY leaves.
        if unannotated_binary
            && ty.is_geospatial()
            && !declared_leaf_matches_final(&hint.data_type, &ty)
        {
            Some(strip_geospatial(ty))
        } else {
            Some(ty)
        }
    });
    let explicit_ty = explicit.and_then(|hint| {
        let ty = resolve_leaf_hint_checked(
            base.data_type(),
            physical,
            unannotated_binary,
            &hint.data_type,
            hint.dict_is_ordered,
        )?;
        if unannotated_binary
            && ty.is_geospatial()
            && !declared_leaf_matches_final(&hint.data_type, &ty)
        {
            Some(strip_geospatial(ty))
        } else {
            Some(ty)
        }
    });
    let matched_embedded = embedded.filter(|_| embedded_ty.is_some());
    let matched_explicit = explicit.filter(|_| explicit_ty.is_some());

    let mut data_type = if physical == PhysicalType::INT96
        && let Some(int96) = &options.int96
    {
        IrType::Timestamp(int96.unit, int96.timezone.clone())
    } else {
        match (explicit_ty, embedded_ty) {
            (Some(exp_ty), Some(emb_ty)) => {
                // Mirror atomic extension inheritance: a same-storage plain
                // explicit hint without an extension keeps the embedded
                // geospatial type on unannotated BYTE_ARRAY leaves.
                if unannotated_binary
                    && !exp_ty.is_geospatial()
                    && emb_ty.is_geospatial()
                    && matched_explicit.is_some_and(|exp| !has_extension(&exp.metadata))
                    && matched_embedded
                        .is_some_and(|emb| declared_leaf_matches_final(&emb.data_type, &exp_ty))
                {
                    exp_ty.with_geospatial_from(&emb_ty)?
                } else {
                    exp_ty
                }
            }
            (Some(exp_ty), None) => exp_ty,
            (None, Some(emb_ty)) => emb_ty,
            (None, None) => base.data_type().clone(),
        }
    };
    if options.binary_as_string && unannotated_binary {
        data_type = binary_as_string(data_type);
    }
    if options.force_view_types {
        data_type = view_type(data_type);
    }
    let leaf_lossy = lossy(base.data_type(), physical, &data_type);
    let compat = HintCompat {
        embedded: matched_embedded
            .is_some_and(|hint| declared_leaf_matches_final(&hint.data_type, &data_type)),
        explicit: matched_explicit
            .is_some_and(|hint| declared_leaf_matches_final(&hint.data_type, &data_type)),
    };
    let mut field = rebuild_field(base, data_type, matched_embedded, matched_explicit, compat);
    match time_utc_flag(primitive) {
        Some(true) if !time_adjusted_to_utc(field.metadata()) => {
            field
                .metadata_mut()
                .insert(ADJUSTED_TO_UTC_META_KEY.to_string(), "true".to_string());
        }
        Some(false) if time_adjusted_to_utc(field.metadata()) => {
            field.metadata_mut().remove(ADJUSTED_TO_UTC_META_KEY);
        }
        _ => {}
    }
    Ok((
        ParquetField::new(
            field,
            node.rep_level(),
            node.def_level(),
            node.nullable(),
            node.kind().clone(),
        )
        .with_lossy(leaf_lossy),
        compat,
    ))
}

fn apply_hint(
    root: &ParquetField,
    root_embedded: Option<&HintField>,
    root_explicit: Option<&HintField>,
    context: &HintContext<'_>,
) -> Result<ParquetField> {
    #[derive(Clone, Copy)]
    struct MapNodeHint<'a> {
        field: &'a HintField,
        entries: &'a HintField,
        key_name: &'a str,
        value_name: &'a str,
        sorted: bool,
    }

    enum Step<'a> {
        Enter(
            &'a ParquetField,
            Option<&'a HintField>,
            Option<&'a HintField>,
        ),
        Struct {
            node: &'a ParquetField,
            embedded: Option<&'a HintField>,
            explicit: Option<&'a HintField>,
            embedded_shape_matches: bool,
            explicit_shape_matches: bool,
            count: usize,
        },
        List(
            &'a ParquetField,
            Option<&'a HintField>,
            Option<&'a HintField>,
        ),
        Map(
            &'a ParquetField,
            Option<MapNodeHint<'a>>,
            Option<MapNodeHint<'a>>,
            bool,
        ),
    }
    let mut stack = vec![Step::Enter(root, root_embedded, root_explicit)];
    let mut out: Vec<(ParquetField, HintCompat)> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node, embedded, explicit) => match node.kind() {
                ParquetFieldKind::Primitive { leaf } => {
                    out.push(apply_hint_primitive(
                        node, *leaf, embedded, explicit, context,
                    )?);
                }
                ParquetFieldKind::Struct { children } => {
                    let embedded_children = match embedded.map(|h| &h.data_type) {
                        Some(HintType::Struct(hints)) if same_names(children, hints) => {
                            Some(hints.as_slice())
                        }
                        _ => None,
                    };
                    let matched_embedded = embedded.filter(|_| embedded_children.is_some());

                    let explicit_children = match explicit.map(|h| &h.data_type) {
                        Some(HintType::Struct(hints)) => Some(hints.as_slice()),
                        _ => None,
                    };
                    let matched_explicit = explicit.filter(|_| explicit_children.is_some());
                    let explicit_lookup =
                        HintLookup::new(children, explicit_children, HintMatching::ByName);
                    let explicit_shape_matches =
                        explicit_children.is_some_and(|hints| same_names(children, hints));

                    stack.push(Step::Struct {
                        node,
                        embedded: matched_embedded,
                        explicit: matched_explicit,
                        embedded_shape_matches: embedded_children.is_some(),
                        explicit_shape_matches,
                        count: children.len(),
                    });
                    for (i, child) in children.iter().enumerate().rev() {
                        stack.push(Step::Enter(
                            child,
                            embedded_children.and_then(|h| h.get(i)),
                            explicit_lookup.get(i, child.field().name()),
                        ));
                    }
                }
                ParquetFieldKind::List { element } => {
                    let (matched_embedded, embedded_element) = match_list_hint(embedded);
                    let (matched_explicit, explicit_element) = match_list_hint(explicit);
                    stack.push(Step::List(node, matched_embedded, matched_explicit));
                    stack.push(Step::Enter(element, embedded_element, explicit_element));
                }
                ParquetFieldKind::Map { key, value } => {
                    let IrType::Map(_) = node.field().data_type() else {
                        return Err(ParquetError::general_fmt(format_args!(
                            "The assembly tree has a map '{}' of type {}",
                            node.field().name(),
                            node.field().data_type()
                        )));
                    };
                    let matched_embedded = match_map_hint(embedded);
                    let matched_explicit = match_map_hint(explicit);
                    let sorted = matched_explicit
                        .as_ref()
                        .or(matched_embedded.as_ref())
                        .is_some_and(|m| m.sorted);
                    stack.push(Step::Map(
                        node,
                        matched_embedded.as_ref().map(|m| MapNodeHint {
                            field: m.field,
                            entries: m.entries,
                            key_name: m.key.name.as_str(),
                            value_name: m.value.name.as_str(),
                            sorted: m.sorted,
                        }),
                        matched_explicit.as_ref().map(|m| MapNodeHint {
                            field: m.field,
                            entries: m.entries,
                            key_name: m.key.name.as_str(),
                            value_name: m.value.name.as_str(),
                            sorted: m.sorted,
                        }),
                        sorted,
                    ));
                    stack.push(Step::Enter(
                        value,
                        matched_embedded.as_ref().map(|m| m.value),
                        matched_explicit.as_ref().map(|m| m.value),
                    ));
                    stack.push(Step::Enter(
                        key,
                        matched_embedded.as_ref().map(|m| m.key),
                        matched_explicit.as_ref().map(|m| m.key),
                    ));
                }
            },
            Step::Struct {
                node,
                embedded,
                explicit,
                embedded_shape_matches,
                explicit_shape_matches,
                count,
            } => {
                let start = out.len() - count;
                let items = out.split_off(start);
                let mut compat = HintCompat {
                    embedded: embedded_shape_matches,
                    explicit: explicit_shape_matches,
                };
                let mut children = Vec::with_capacity(items.len());
                for (child, child_compat) in items {
                    compat.embedded &= child_compat.embedded;
                    compat.explicit &= child_compat.explicit;
                    children.push(child);
                }
                let fields = children.iter().map(|c| c.field().clone()).collect();
                out.push((
                    ParquetField::new(
                        rebuild_field(
                            node.field(),
                            IrType::Struct(fields),
                            embedded,
                            explicit,
                            compat,
                        ),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Struct { children },
                    ),
                    compat,
                ));
            }
            Step::List(node, embedded, explicit) => {
                let (element, elem_compat) = out.pop().expect("list element processed");
                let item = Box::new(element.field().clone());
                let data_type = match explicit.or(embedded).map(|h| &h.data_type) {
                    Some(HintType::LargeList(_)) => IrType::LargeList(item),
                    Some(HintType::ListView(_)) => IrType::ListView(item),
                    Some(HintType::LargeListView(_)) => IrType::LargeListView(item),
                    Some(HintType::FixedSizeList(_, size)) => {
                        IrType::FixedSizeList(item, *size as u32)
                    }
                    _ => IrType::List(item),
                };
                let compat = HintCompat {
                    embedded: elem_compat.embedded
                        && embedded.is_some_and(|h| {
                            declared_list_kind_matches_final(&h.data_type, &data_type)
                        }),
                    explicit: elem_compat.explicit
                        && explicit.is_some_and(|h| {
                            declared_list_kind_matches_final(&h.data_type, &data_type)
                        }),
                };
                out.push((
                    ParquetField::new(
                        rebuild_field(node.field(), data_type, embedded, explicit, compat),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::List {
                            element: Box::new(element),
                        },
                    ),
                    compat,
                ));
            }
            Step::Map(node, embedded, explicit, sorted) => {
                let (value, val_compat) = out.pop().expect("map value processed");
                let (key, key_compat) = out.pop().expect("map key processed");
                let IrType::Map(base_map) = node.field().data_type() else {
                    unreachable!("checked on enter");
                };
                let key_name = key.field().name();
                let value_name = value.field().name();
                let entries_compat = HintCompat {
                    embedded: embedded
                        .is_some_and(|m| m.key_name == key_name && m.value_name == value_name)
                        && key_compat.embedded
                        && val_compat.embedded,
                    explicit: explicit
                        .is_some_and(|m| m.key_name == key_name && m.value_name == value_name)
                        && key_compat.explicit
                        && val_compat.explicit,
                };
                let map_compat = HintCompat {
                    embedded: entries_compat.embedded
                        && embedded.is_some_and(|m| m.sorted == sorted),
                    explicit: entries_compat.explicit
                        && explicit.is_some_and(|m| m.sorted == sorted),
                };
                let entries_meta = merge_field_metadata(
                    &base_map.entries_meta,
                    embedded.map(|m| &m.entries.metadata),
                    explicit.map(|m| &m.entries.metadata),
                    entries_compat,
                );
                let next_map = IrMap::new(
                    base_map.entries_name.clone(),
                    key.field().clone(),
                    value.field().clone(),
                    sorted,
                )
                .with_entries_meta(entries_meta);
                out.push((
                    ParquetField::new(
                        rebuild_field(
                            node.field(),
                            IrType::Map(Box::new(next_map)),
                            embedded.map(|m| m.field),
                            explicit.map(|m| m.field),
                            map_compat,
                        ),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Map {
                            key: Box::new(key),
                            value: Box::new(value),
                        },
                    ),
                    map_compat,
                ));
            }
        }
    }
    Ok(out.pop().expect("root node processed").0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use par1_format::metadata::KeyValue;
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{
        ConvertedType, DecimalType, LogicalType, PhysicalType, Repetition, TimeUnit as ParquetUnit,
        TimestampType,
    };

    use crate::schema::read::{
        ARROW_EXTENSION_METADATA_META_KEY, ARROW_EXTENSION_NAME_META_KEY, ARROW_SCHEMA_META_KEY,
        HintField, HintSchema, HintType, Int96Timestamp, ReadSchemaOptions, parquet_to_schema,
        parquet_to_schema_with_hints,
    };
    use crate::schema::{
        DictKey, IrField, IrMap, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY, TimeUnit,
    };

    fn meta(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn hint_field(name: &str, data_type: HintType, entries: &[(&str, &str)]) -> HintField {
        HintField {
            name: name.to_owned(),
            data_type,
            dict_is_ordered: None,
            metadata: meta(entries),
        }
    }

    #[test]
    fn apply_hints_preserves_thrift_field_ids_over_omitted_or_conflicting_hints() {
        let id = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .with_id(10)
            .build()
            .unwrap();
        let name = PrimitiveType::builder("name", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(20)
            .build()
            .unwrap();
        let extra = PrimitiveType::builder("extra", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let tag = PrimitiveType::builder("tag", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(41)
            .build()
            .unwrap();
        let meta = GroupType::builder("meta")
            .with_repetition(Repetition::OPTIONAL)
            .with_id(40)
            .with_fields(vec![tag.into()])
            .build()
            .unwrap();
        let element = PrimitiveType::builder("element", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(51)
            .build()
            .unwrap();
        let list_repeated = GroupType::builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![element.into()])
            .build()
            .unwrap();
        let items = GroupType::builder("items")
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::LIST)
            .with_id(50)
            .with_fields(vec![list_repeated.into()])
            .build()
            .unwrap();
        let map_key = PrimitiveType::builder("key", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::String)
            .with_id(62)
            .build()
            .unwrap();
        let map_val = PrimitiveType::builder("value", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(63)
            .build()
            .unwrap();
        let map_entries = GroupType::builder("key_value")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![map_key.into(), map_val.into()])
            .with_id(61)
            .build()
            .unwrap();
        let attrs = GroupType::builder("attrs")
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::MAP)
            .with_id(60)
            .with_fields(vec![map_entries.into()])
            .build()
            .unwrap();
        let root = GroupType::builder("root")
            .with_fields(vec![
                id.into(),
                name.into(),
                extra.into(),
                meta.into(),
                items.into(),
                attrs.into(),
            ])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let hint_schema = IrSchema::new(vec![
            // Omits PARQUET:field_id, adds custom metadata.
            IrField::new("id", IrType::Int64, false)
                .with_metadata([("col.hint".to_owned(), "keep".to_owned())]),
            // Conflicting PARQUET:field_id + custom metadata + hinted view type.
            IrField::new("name", IrType::Utf8View, true).with_metadata([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "999".to_owned()),
                ("custom.name".to_owned(), "yes".to_owned()),
            ]),
            // File has no Thrift field_id -> hint's PARQUET:field_id is attached.
            IrField::new("extra", IrType::Int64, true).with_metadata([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "30".to_owned()),
                ("extra.meta".to_owned(), "attached".to_owned()),
            ]),
            // Struct with conflicting parent id and omitted child id + hinted child type.
            IrField::new(
                "meta",
                IrType::Struct(Box::new([IrField::new("tag", IrType::LargeUtf8, true)
                    .with_metadata([("tag.note".to_owned(), "v1".to_owned())])])),
                true,
            )
            .with_metadata([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "400".to_owned()),
                ("meta.note".to_owned(), "struct".to_owned()),
            ]),
            // List with omitted parent id and conflicting element id + hinted LargeList.
            IrField::new(
                "items",
                IrType::LargeList(Box::new(
                    IrField::new("element", IrType::Int32, true)
                        .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_owned(), "510".to_owned())]),
                )),
                true,
            )
            .with_metadata([("list.note".to_owned(), "large".to_owned())]),
            // Map with conflicting ids on map/entries/key and omitted id on value.
            IrField::new(
                "attrs",
                IrType::Map(Box::new(
                    IrMap::new(
                        "key_value",
                        IrField::new("key", IrType::Utf8View, false).with_metadata([(
                            PARQUET_FIELD_ID_META_KEY.to_owned(),
                            "620".to_owned(),
                        )]),
                        IrField::new("value", IrType::Int64, true)
                            .with_metadata([("val.note".to_owned(), "ok".to_owned())]),
                        true,
                    )
                    .with_entries_meta(BTreeMap::from([
                        (PARQUET_FIELD_ID_META_KEY.to_owned(), "610".to_owned()),
                        ("entries.note".to_owned(), "kv".to_owned()),
                    ])),
                )),
                true,
            )
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_owned(), "600".to_owned())]),
        ]);
        let hint = HintSchema::from(&hint_schema);

        let mapping =
            parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), Some(&hint)).unwrap();
        let fields = mapping.schema().fields();

        // 1. Omitted in hint -> Thrift id preserved, custom hint metadata kept.
        assert_eq!(fields[0].field_id(), Some(10));
        assert_eq!(
            fields[0].metadata().get("col.hint").map(String::as_str),
            Some("keep")
        );

        // 2. Conflicting in hint -> Thrift id wins, custom metadata + Utf8View kept.
        assert_eq!(fields[1].field_id(), Some(20));
        assert_eq!(fields[1].data_type(), &IrType::Utf8View);
        assert_eq!(
            fields[1].metadata().get("custom.name").map(String::as_str),
            Some("yes")
        );

        // 3. Absent in Thrift -> hinted PARQUET:field_id attached.
        assert_eq!(fields[2].field_id(), Some(30));
        assert_eq!(
            fields[2].metadata().get("extra.meta").map(String::as_str),
            Some("attached")
        );

        // 4. Nested struct preserves Thrift ids on parent and child.
        assert_eq!(fields[3].field_id(), Some(40));
        assert_eq!(
            fields[3].metadata().get("meta.note").map(String::as_str),
            Some("struct")
        );
        let IrType::Struct(meta_children) = fields[3].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(meta_children[0].field_id(), Some(41));
        assert_eq!(meta_children[0].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            meta_children[0]
                .metadata()
                .get("tag.note")
                .map(String::as_str),
            Some("v1")
        );

        // 5. List preserves Thrift ids on list and element while adopting LargeList.
        assert_eq!(fields[4].field_id(), Some(50));
        assert_eq!(
            fields[4].metadata().get("list.note").map(String::as_str),
            Some("large")
        );
        let IrType::LargeList(elem_field) = fields[4].data_type() else {
            panic!("expected large list");
        };
        assert_eq!(elem_field.field_id(), Some(51));

        // 6. Map preserves Thrift ids on map, synthetic entries struct, key, and value.
        assert_eq!(fields[5].field_id(), Some(60));
        let IrType::Map(mapped) = fields[5].data_type() else {
            panic!("expected map");
        };
        assert!(mapped.sorted);
        assert_eq!(
            mapped
                .entries_meta
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("61")
        );
        assert_eq!(
            mapped.entries_meta.get("entries.note").map(String::as_str),
            Some("kv")
        );
        assert_eq!(mapped.key.field_id(), Some(62));
        assert_eq!(mapped.key.data_type(), &IrType::Utf8View);
        assert_eq!(mapped.value.field_id(), Some(63));
        assert_eq!(
            mapped.value.metadata().get("val.note").map(String::as_str),
            Some("ok")
        );
    }

    #[test]
    fn explicit_hint_matches_partial_reordered_superset_and_exact_stays_exact() {
        let id = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .with_id(10)
            .build()
            .unwrap();
        let name = PrimitiveType::builder("name", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(20)
            .build()
            .unwrap();
        let raw = PrimitiveType::builder("raw", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let code = PrimitiveType::builder("code", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(31)
            .build()
            .unwrap();
        let note = PrimitiveType::builder("note", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let ts = PrimitiveType::builder("ts", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let group = GroupType::builder("meta")
            .with_repetition(Repetition::OPTIONAL)
            .with_id(30)
            .with_fields(vec![code.into(), note.into(), ts.into()])
            .build()
            .unwrap();
        let root = GroupType::builder("root")
            .with_fields(vec![id.into(), name.into(), raw.into(), group.into()])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let default_mapping =
            parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();

        // Partial, reordered, and superset explicit hint at both root and nested struct.
        let explicit = HintSchema {
            fields: vec![
                hint_field("ghost", HintType::Ir(IrType::Int32), &[("ghost", "1")]),
                hint_field(
                    "meta",
                    HintType::Struct(vec![
                        hint_field(
                            "ts",
                            HintType::Ir(IrType::Timestamp(
                                TimeUnit::Microsecond,
                                Some("UTC".into()),
                            )),
                            &[("ts.meta", "utc")],
                        ),
                        hint_field("extra_nested", HintType::Ir(IrType::Int64), &[]),
                        hint_field("code", HintType::Ir(IrType::Utf8View), &[("code.k", "v")]),
                    ]),
                    &[("meta.k", "v")],
                ),
                hint_field("name", HintType::Ir(IrType::LargeUtf8), &[("name.k", "v")]),
            ],
            metadata: BTreeMap::new(),
        };

        let mapping = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            None,
            Some(&explicit),
        )
        .unwrap();
        let fields = mapping.schema().fields();
        let names: Vec<&str> = fields.iter().map(IrField::name).collect();
        assert_eq!(names, vec!["id", "name", "raw", "meta"]);
        assert_eq!(fields[0].data_type(), &IrType::Int64);
        assert_eq!(fields[0].field_id(), Some(10));
        assert_eq!(fields[0].metadata().len(), 1);
        assert_eq!(fields[1].data_type(), &IrType::LargeUtf8);
        assert_eq!(fields[1].field_id(), Some(20));
        assert_eq!(
            fields[1].metadata().get("name.k").map(String::as_str),
            Some("v")
        );
        assert_eq!(fields[2].data_type(), &IrType::Binary);
        assert_eq!(fields[3].field_id(), Some(30));
        assert_eq!(
            fields[3].metadata().get("meta.k").map(String::as_str),
            Some("v")
        );
        let IrType::Struct(children) = fields[3].data_type() else {
            panic!("expected struct");
        };
        let child_names: Vec<&str> = children.iter().map(IrField::name).collect();
        assert_eq!(child_names, vec!["code", "note", "ts"]);
        assert_eq!(children[0].data_type(), &IrType::Utf8View);
        assert_eq!(children[0].field_id(), Some(31));
        assert_eq!(
            children[0].metadata().get("code.k").map(String::as_str),
            Some("v")
        );
        assert_eq!(children[1].data_type(), &IrType::Utf8);
        assert!(children[1].metadata().is_empty());
        assert_eq!(
            children[2].data_type(),
            &IrType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        );
        assert_eq!(
            children[2].metadata().get("ts.meta").map(String::as_str),
            Some("utc")
        );
        // Repetition and definition levels are untouched by hints.
        for (mapped_node, default_node) in mapping.fields().iter().zip(default_mapping.fields()) {
            assert_eq!(mapped_node.rep_level(), default_node.rep_level());
            assert_eq!(mapped_node.def_level(), default_node.def_level());
        }

        // `parquet_to_schema` retains exact matching at the root.
        let exact_root = parquet_to_schema(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&explicit),
        )
        .unwrap();
        assert_eq!(exact_root.schema(), default_mapping.schema());

        // `parquet_to_schema` also retains exact matching inside nested structs.
        let exact_root_partial_struct = HintSchema {
            fields: vec![
                hint_field("id", HintType::Ir(IrType::Int64), &[]),
                hint_field("name", HintType::Ir(IrType::LargeUtf8), &[]),
                hint_field("raw", HintType::Ir(IrType::Binary), &[]),
                hint_field(
                    "meta",
                    HintType::Struct(vec![hint_field(
                        "code",
                        HintType::Ir(IrType::Utf8View),
                        &[("nested.k", "ignored")],
                    )]),
                    &[("meta.k", "ignored")],
                ),
            ],
            metadata: BTreeMap::new(),
        };
        let exact_nested = parquet_to_schema(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&exact_root_partial_struct),
        )
        .unwrap();
        assert_eq!(
            exact_nested.schema().fields()[1].data_type(),
            &IrType::LargeUtf8
        );
        assert_eq!(exact_nested.schema().fields()[3].metadata().len(), 1);
        let IrType::Struct(exact_children) = exact_nested.schema().fields()[3].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(exact_children[0].data_type(), &IrType::Utf8);
        assert_eq!(exact_children[0].metadata().len(), 1);
    }

    #[test]
    fn explicit_hint_ignores_ambiguous_duplicate_names_in_parquet_or_hint() {
        let str_col = |name: &str| {
            PrimitiveType::builder(name, PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .build()
                .unwrap()
                .into()
        };

        // 1. Duplicate name in the explicit hint is ignored while unique siblings match.
        let unique_schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![str_col("a"), str_col("b"), str_col("c")])
                .build()
                .unwrap(),
        );
        let dup_hint = HintSchema {
            fields: vec![
                hint_field("a", HintType::Ir(IrType::Utf8View), &[("dup", "1")]),
                hint_field("a", HintType::Ir(IrType::LargeUtf8), &[("dup", "2")]),
                hint_field("c", HintType::Ir(IrType::Utf8View), &[("ok", "yes")]),
            ],
            metadata: BTreeMap::new(),
        };
        let mapping = parquet_to_schema_with_hints(
            &unique_schema,
            None,
            &ReadSchemaOptions::default(),
            None,
            Some(&dup_hint),
        )
        .unwrap();
        let fields = mapping.schema().fields();
        assert_eq!(fields[0].data_type(), &IrType::Utf8);
        assert!(fields[0].metadata().is_empty());
        assert_eq!(fields[1].data_type(), &IrType::Utf8);
        assert_eq!(fields[2].data_type(), &IrType::Utf8View);
        assert_eq!(
            fields[2].metadata().get("ok").map(String::as_str),
            Some("yes")
        );

        // 2. Duplicate names in Parquet (root and nested struct, including 3x duplicates)
        //    are ignored when matching by name, while unique siblings still match.
        let nested = GroupType::builder("s")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![str_col("k"), str_col("k"), str_col("ok")])
            .build()
            .unwrap();
        let dup_parquet_schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    str_col("dup"),
                    str_col("dup"),
                    str_col("dup"),
                    str_col("unique"),
                    nested.into(),
                ])
                .build()
                .unwrap(),
        );
        let explicit = HintSchema {
            fields: vec![
                hint_field("dup", HintType::Ir(IrType::Utf8View), &[("bad", "1")]),
                hint_field("unique", HintType::Ir(IrType::LargeUtf8), &[("u", "1")]),
                hint_field(
                    "s",
                    HintType::Struct(vec![
                        hint_field("k", HintType::Ir(IrType::Utf8View), &[("bad", "2")]),
                        hint_field("ok", HintType::Ir(IrType::LargeUtf8), &[("k_ok", "1")]),
                    ]),
                    &[("s_ok", "1")],
                ),
            ],
            metadata: BTreeMap::new(),
        };
        let mapped = parquet_to_schema_with_hints(
            &dup_parquet_schema,
            None,
            &ReadSchemaOptions::default(),
            None,
            Some(&explicit),
        )
        .unwrap();
        let fields = mapped.schema().fields();
        for field in fields.iter().take(3) {
            assert_eq!(field.data_type(), &IrType::Utf8);
            assert!(field.metadata().is_empty());
        }
        assert_eq!(fields[3].data_type(), &IrType::LargeUtf8);
        assert_eq!(fields[3].metadata().get("u").map(String::as_str), Some("1"));
        assert_eq!(
            fields[4].metadata().get("s_ok").map(String::as_str),
            Some("1")
        );
        let IrType::Struct(s_children) = fields[4].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(s_children[0].data_type(), &IrType::Utf8);
        assert!(s_children[0].metadata().is_empty());
        assert_eq!(s_children[1].data_type(), &IrType::Utf8);
        assert!(s_children[1].metadata().is_empty());
        assert_eq!(s_children[2].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            s_children[2].metadata().get("k_ok").map(String::as_str),
            Some("1")
        );

        // 3. Same length but non-matching order/names with duplicates still marks ambiguous.
        let pair_dup = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![str_col("x"), str_col("x")])
                .build()
                .unwrap(),
        );
        let pair_hint = HintSchema {
            fields: vec![
                hint_field("x", HintType::Ir(IrType::Utf8View), &[("bad", "1")]),
                hint_field("y", HintType::Ir(IrType::Utf8View), &[]),
            ],
            metadata: BTreeMap::new(),
        };
        let mapped_pair = parquet_to_schema_with_hints(
            &pair_dup,
            None,
            &ReadSchemaOptions::default(),
            None,
            Some(&pair_hint),
        )
        .unwrap();
        assert_eq!(mapped_pair.schema().fields()[0].data_type(), &IrType::Utf8);
        assert_eq!(mapped_pair.schema().fields()[1].data_type(), &IrType::Utf8);
        assert!(mapped_pair.schema().fields()[0].metadata().is_empty());
        assert!(mapped_pair.schema().fields()[1].metadata().is_empty());
    }

    #[test]
    fn layered_hints_enforce_four_tier_priority_for_fields_and_schema_metadata() {
        let id = PrimitiveType::builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .with_id(10)
            .build()
            .unwrap();
        let name = PrimitiveType::builder("name", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(20)
            .build()
            .unwrap();
        let title = PrimitiveType::builder("title", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let ts = PrimitiveType::builder("ts", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let tag = PrimitiveType::builder("tag", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .with_id(31)
            .build()
            .unwrap();
        let extra = PrimitiveType::builder("extra", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let group = GroupType::builder("meta")
            .with_repetition(Repetition::OPTIONAL)
            .with_id(30)
            .with_fields(vec![tag.into(), extra.into()])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    id.into(),
                    name.into(),
                    title.into(),
                    ts.into(),
                    group.into(),
                ])
                .build()
                .unwrap(),
        );

        let kv = vec![
            KeyValue::new(ARROW_SCHEMA_META_KEY.to_owned(), Some("raw-ipc".to_owned())),
            KeyValue::new("pq.only".to_owned(), Some("pq".to_owned())),
            KeyValue::new("shared.all".to_owned(), Some("from_pq".to_owned())),
            KeyValue::new("pq.noval".to_owned(), None),
        ];

        let embedded = HintSchema {
            fields: vec![
                hint_field(
                    "id",
                    HintType::Ir(IrType::Int64),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "100"),
                        ("emb.id", "e"),
                        ("shared.id", "emb"),
                    ],
                ),
                hint_field(
                    "name",
                    HintType::Ir(IrType::LargeUtf8),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "200"),
                        ("emb.name", "e"),
                        ("shared.name", "emb"),
                    ],
                ),
                hint_field(
                    "title",
                    HintType::Ir(IrType::LargeUtf8),
                    &[(PARQUET_FIELD_ID_META_KEY, "25"), ("emb.title", "e")],
                ),
                hint_field(
                    "ts",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))),
                    &[("ts.emb", "e"), ("ts.src", "emb")],
                ),
                hint_field(
                    "meta",
                    HintType::Struct(vec![
                        hint_field(
                            "tag",
                            HintType::Ir(IrType::LargeUtf8),
                            &[("tag.emb", "e"), ("tag.shared", "emb")],
                        ),
                        hint_field("extra", HintType::Ir(IrType::LargeUtf8), &[("e.emb", "e")]),
                    ]),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "300"),
                        ("meta.emb", "e"),
                        ("meta.shared", "emb"),
                    ],
                ),
            ],
            metadata: meta(&[
                ("emb.only", "emb"),
                ("shared.hints", "from_emb"),
                ("shared.all", "from_emb"),
                ("pq.noval", "from_emb"),
            ]),
        };

        // Partial, reordered explicit hint; includes same-type `Int64` for `ts` which
        // must override embedded `Timestamp`.
        let explicit = HintSchema {
            fields: vec![
                hint_field("ts", HintType::Ir(IrType::Int64), &[("ts.src", "exp")]),
                hint_field(
                    "name",
                    HintType::Ir(IrType::Utf8View),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "201"),
                        ("exp.name", "x"),
                        ("shared.name", "exp"),
                    ],
                ),
                hint_field(
                    "meta",
                    HintType::Struct(vec![hint_field(
                        "tag",
                        HintType::Ir(IrType::Utf8View),
                        &[
                            (PARQUET_FIELD_ID_META_KEY, "311"),
                            ("tag.exp", "x"),
                            ("tag.shared", "exp"),
                        ],
                    )]),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "301"),
                        ("meta.exp", "x"),
                        ("meta.shared", "exp"),
                    ],
                ),
            ],
            metadata: meta(&[
                ("exp.only", "exp"),
                ("shared.hints", "from_exp"),
                ("shared.all", "from_exp"),
            ]),
        };

        let mapping = parquet_to_schema_with_hints(
            &schema,
            Some(&kv),
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit),
        )
        .unwrap();

        // Top-level schema metadata: Parquet KV (no ARROW:schema) > explicit > embedded.
        let sm = mapping.schema().metadata();
        assert!(!sm.contains_key(ARROW_SCHEMA_META_KEY));
        assert_eq!(sm.get("pq.only").map(String::as_str), Some("pq"));
        assert_eq!(sm.get("shared.all").map(String::as_str), Some("from_pq"));
        assert_eq!(sm.get("shared.hints").map(String::as_str), Some("from_exp"));
        assert_eq!(sm.get("exp.only").map(String::as_str), Some("exp"));
        assert_eq!(sm.get("emb.only").map(String::as_str), Some("emb"));
        assert_eq!(sm.get("pq.noval").map(String::as_str), Some("from_emb"));

        let fields = mapping.schema().fields();
        // `id`: omitted in explicit -> embedded underneath Thrift id.
        assert_eq!(fields[0].field_id(), Some(10));
        assert_eq!(
            fields[0].metadata().get("emb.id").map(String::as_str),
            Some("e")
        );
        // `name`: explicit type + layered metadata underneath Thrift id.
        assert_eq!(fields[1].data_type(), &IrType::Utf8View);
        assert_eq!(fields[1].field_id(), Some(20));
        assert_eq!(
            fields[1].metadata().get("emb.name").map(String::as_str),
            Some("e")
        );
        assert_eq!(
            fields[1].metadata().get("exp.name").map(String::as_str),
            Some("x")
        );
        assert_eq!(
            fields[1].metadata().get("shared.name").map(String::as_str),
            Some("exp")
        );
        // `title`: no Thrift id, omitted in explicit -> embedded id & type.
        assert_eq!(fields[2].data_type(), &IrType::LargeUtf8);
        assert_eq!(fields[2].field_id(), Some(25));
        // `ts`: explicit same-type `Int64` beats embedded `Timestamp`, overlays metadata.
        assert_eq!(fields[3].data_type(), &IrType::Int64);
        assert_eq!(
            fields[3].metadata().get("ts.emb").map(String::as_str),
            Some("e")
        );
        assert_eq!(
            fields[3].metadata().get("ts.src").map(String::as_str),
            Some("exp")
        );
        // `meta`: struct metadata layered under Thrift id; `tag` overridden, `extra` from embedded.
        assert_eq!(fields[4].field_id(), Some(30));
        assert_eq!(
            fields[4].metadata().get("meta.emb").map(String::as_str),
            Some("e")
        );
        assert_eq!(
            fields[4].metadata().get("meta.exp").map(String::as_str),
            Some("x")
        );
        assert_eq!(
            fields[4].metadata().get("meta.shared").map(String::as_str),
            Some("exp")
        );
        let IrType::Struct(children) = fields[4].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(children[0].data_type(), &IrType::Utf8View);
        assert_eq!(children[0].field_id(), Some(31));
        assert_eq!(
            children[0].metadata().get("tag.emb").map(String::as_str),
            Some("e")
        );
        assert_eq!(
            children[0].metadata().get("tag.exp").map(String::as_str),
            Some("x")
        );
        assert_eq!(
            children[0].metadata().get("tag.shared").map(String::as_str),
            Some("exp")
        );
        assert_eq!(children[1].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            children[1].metadata().get("e.emb").map(String::as_str),
            Some("e")
        );
    }

    #[test]
    fn incompatible_and_unsupported_hints_fall_back_locally_without_metadata_leakage() {
        let str_col = |name: &str| {
            PrimitiveType::builder(name, PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .build()
                .unwrap()
        };
        let ts_utc = PrimitiveType::builder("ts_utc", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::Timestamp(TimestampType {
                is_adjusted_to_utc: true,
                unit: ParquetUnit::MICROS,
            }))
            .build()
            .unwrap();
        let dec = PrimitiveType::builder("dec", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_length(16)
            .with_precision(10)
            .with_scale(2)
            .with_logical_type(LogicalType::Decimal(DecimalType {
                precision: 10,
                scale: 2,
            }))
            .build()
            .unwrap();
        let grp = GroupType::builder("grp")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![str_col("child").into()])
            .build()
            .unwrap();
        let plain_int = PrimitiveType::builder("plain_int", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let int96_ok = PrimitiveType::builder("int96_ok", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let int96_bad = PrimitiveType::builder("int96_bad", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let raw_bin = PrimitiveType::builder("raw_bin", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();

        let schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    str_col("s_incompat").into(),
                    str_col("s_unsup").into(),
                    str_col("s_dict_unwrap").into(),
                    str_col("s_dict_unsup").into(),
                    str_col("s_dict_incompat").into(),
                    ts_utc.into(),
                    dec.into(),
                    grp.into(),
                    plain_int.into(),
                    int96_ok.into(),
                    int96_bad.into(),
                    raw_bin.into(),
                ])
                .build()
                .unwrap(),
        );

        let embedded = HintSchema {
            fields: vec![
                hint_field(
                    "s_incompat",
                    HintType::Ir(IrType::LargeUtf8),
                    &[("src", "emb")],
                ),
                hint_field(
                    "s_unsup",
                    HintType::Ir(IrType::LargeUtf8),
                    &[("src", "emb")],
                ),
                hint_field(
                    "s_dict_unwrap",
                    HintType::Ir(IrType::LargeUtf8),
                    &[("src", "emb")],
                ),
                hint_field(
                    "s_dict_unsup",
                    HintType::Ir(IrType::LargeUtf8),
                    &[("src", "emb")],
                ),
                hint_field(
                    "s_dict_incompat",
                    HintType::Unsupported,
                    &[("emb_leak", "1")],
                ),
                hint_field(
                    "ts_utc",
                    HintType::Ir(IrType::Timestamp(
                        TimeUnit::Microsecond,
                        Some("America/New_York".into()),
                    )),
                    &[("src", "emb")],
                ),
                hint_field(
                    "dec",
                    HintType::Ir(IrType::Decimal64(10, 2)),
                    &[("src", "emb")],
                ),
                hint_field(
                    "grp",
                    HintType::Struct(vec![hint_field(
                        "child",
                        HintType::Ir(IrType::LargeUtf8),
                        &[("c", "emb")],
                    )]),
                    &[("g", "emb")],
                ),
                hint_field("plain_int", HintType::Unsupported, &[("emb_leak", "1")]),
                hint_field(
                    "int96_ok",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Microsecond, None)),
                    &[("i96.emb", "e")],
                ),
                hint_field("int96_bad", HintType::Unsupported, &[("emb_leak", "1")]),
                hint_field("raw_bin", HintType::Ir(IrType::Binary), &[("r", "emb")]),
            ],
            metadata: BTreeMap::new(),
        };

        let explicit = HintSchema {
            fields: vec![
                hint_field(
                    "s_incompat",
                    HintType::Ir(IrType::Int64),
                    &[("leak", "bad")],
                ),
                hint_field("s_unsup", HintType::Unsupported, &[("leak", "bad")]),
                hint_field(
                    "s_dict_unwrap",
                    HintType::Dict {
                        key: None,
                        value: Box::new(HintType::Ir(IrType::Utf8View)),
                    },
                    &[("src", "exp")],
                ),
                hint_field(
                    "s_dict_unsup",
                    HintType::Dict {
                        key: None,
                        value: Box::new(HintType::Unsupported),
                    },
                    &[("leak", "bad")],
                ),
                hint_field(
                    "s_dict_incompat",
                    HintType::Dict {
                        key: Some(DictKey::I32),
                        value: Box::new(HintType::Ir(IrType::Int64)),
                    },
                    &[("leak", "bad")],
                ),
                hint_field(
                    "ts_utc",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Microsecond, None)),
                    &[("leak", "bad")],
                ),
                hint_field(
                    "dec",
                    HintType::Ir(IrType::Decimal32(10, 2)),
                    &[("leak", "bad")],
                ),
                hint_field("grp", HintType::Ir(IrType::Int64), &[("leak", "bad")]),
                hint_field("plain_int", HintType::Ir(IrType::Utf8), &[("leak", "bad")]),
                hint_field(
                    "int96_ok",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))),
                    &[("i96.exp", "x")],
                ),
                hint_field("int96_bad", HintType::Ir(IrType::Utf8), &[("leak", "bad")]),
                hint_field(
                    "raw_bin",
                    HintType::Ir(IrType::LargeBinary),
                    &[("r", "exp")],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let options = ReadSchemaOptions {
            binary_as_string: true,
            force_view_types: false,
            int96: Some(Int96Timestamp {
                unit: TimeUnit::Second,
                timezone: Some("UTC".into()),
            }),
        };
        let mapping =
            parquet_to_schema_with_hints(&schema, None, &options, Some(&embedded), Some(&explicit))
                .unwrap();
        let fields = mapping.schema().fields();

        // `s_incompat` and `s_unsup`: fall back to embedded without leaking explicit metadata.
        for idx in [0, 1] {
            assert_eq!(fields[idx].data_type(), &IrType::LargeUtf8);
            assert_eq!(
                fields[idx].metadata().get("src").map(String::as_str),
                Some("emb")
            );
            assert!(!fields[idx].metadata().contains_key("leak"));
        }

        // `s_dict_unwrap`: unsupported dict key unwraps to compatible `Utf8View`.
        assert_eq!(fields[2].data_type(), &IrType::Utf8View);
        assert_eq!(
            fields[2].metadata().get("src").map(String::as_str),
            Some("exp")
        );

        // `s_dict_unsup`: dict unwrapping to `Unsupported` is rejected locally.
        assert_eq!(fields[3].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            fields[3].metadata().get("src").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[3].metadata().contains_key("leak"));

        // `s_dict_incompat`: both hints rejected -> default `Utf8` with no metadata.
        assert_eq!(fields[4].data_type(), &IrType::Utf8);
        assert!(fields[4].metadata().is_empty());

        // `ts_utc`: stripping tz on UTC timestamp rejected -> falls back to embedded NY tz.
        assert_eq!(
            fields[5].data_type(),
            &IrType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into()))
        );
        assert_eq!(
            fields[5].metadata().get("src").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[5].metadata().contains_key("leak"));

        // `dec`: Decimal32(10, 2) overflows 9 digits -> falls back to embedded Decimal64(10, 2).
        assert_eq!(fields[6].data_type(), &IrType::Decimal64(10, 2));
        assert_eq!(
            fields[6].metadata().get("src").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[6].metadata().contains_key("leak"));

        // `grp`: non-struct explicit hint ignored -> falls back to embedded struct and child.
        assert_eq!(
            fields[7].metadata().get("g").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[7].metadata().contains_key("leak"));
        let IrType::Struct(grp_children) = fields[7].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(grp_children[0].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            grp_children[0].metadata().get("c").map(String::as_str),
            Some("emb")
        );

        // `plain_int`: unsupported embedded and incompatible explicit -> default, empty metadata.
        assert_eq!(fields[8].data_type(), &IrType::Int32);
        assert!(fields[8].metadata().is_empty());

        // `int96_ok`: options.int96 overrides type after compatible hint metadata merges.
        assert_eq!(
            fields[9].data_type(),
            &IrType::Timestamp(TimeUnit::Second, Some("UTC".into()))
        );
        assert_eq!(
            fields[9].metadata().get("i96.emb").map(String::as_str),
            Some("e")
        );
        assert_eq!(
            fields[9].metadata().get("i96.exp").map(String::as_str),
            Some("x")
        );

        // `int96_bad`: options.int96 applies without leaking incompatible hint metadata.
        assert_eq!(
            fields[10].data_type(),
            &IrType::Timestamp(TimeUnit::Second, Some("UTC".into()))
        );
        assert!(fields[10].metadata().is_empty());

        // `raw_bin`: explicit LargeBinary -> binary_as_string -> LargeUtf8.
        assert_eq!(fields[11].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            fields[11].metadata().get("r").map(String::as_str),
            Some("exp")
        );

        // `force_view_types` also applies after layered hint resolution.
        let view_options = ReadSchemaOptions {
            force_view_types: true,
            ..options
        };
        let view_mapping = parquet_to_schema_with_hints(
            &schema,
            None,
            &view_options,
            Some(&embedded),
            Some(&explicit),
        )
        .unwrap();
        assert_eq!(
            view_mapping.schema().fields()[11].data_type(),
            &IrType::Utf8View
        );
    }

    #[test]
    fn layered_hints_resolve_lists_and_maps_with_local_fallback() {
        let make_list = |name: &str, list_id: Option<i32>, elem_id: Option<i32>| {
            let mut elem = PrimitiveType::builder("element", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String);
            if let Some(id) = elem_id {
                elem = elem.with_id(id);
            }
            let repeated = GroupType::builder("list")
                .with_repetition(Repetition::REPEATED)
                .with_fields(vec![elem.build().unwrap().into()])
                .build()
                .unwrap();
            let mut list = GroupType::builder(name)
                .with_repetition(Repetition::OPTIONAL)
                .with_converted_type(ConvertedType::LIST)
                .with_fields(vec![repeated.into()]);
            if let Some(id) = list_id {
                list = list.with_id(id);
            }
            list.build().unwrap().into()
        };

        let make_map = |name: &str, ids: Option<(i32, i32, i32, i32)>| {
            let mut k = PrimitiveType::builder("key", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::REQUIRED)
                .with_logical_type(LogicalType::String);
            let mut v = PrimitiveType::builder("value", PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String);
            if let Some((_, _, kid, vid)) = ids {
                k = k.with_id(kid);
                v = v.with_id(vid);
            }
            let mut entries = GroupType::builder("key_value")
                .with_repetition(Repetition::REPEATED)
                .with_fields(vec![k.build().unwrap().into(), v.build().unwrap().into()]);
            if let Some((_, eid, _, _)) = ids {
                entries = entries.with_id(eid);
            }
            let mut map = GroupType::builder(name)
                .with_repetition(Repetition::OPTIONAL)
                .with_converted_type(ConvertedType::MAP)
                .with_fields(vec![entries.build().unwrap().into()]);
            if let Some((mid, _, _, _)) = ids {
                map = map.with_id(mid);
            }
            map.build().unwrap().into()
        };

        let schema = SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    make_list("list_override", Some(10), Some(11)),
                    make_list("list_bad_exp", Some(20), None),
                    make_map("map_override", Some((30, 31, 32, 33))),
                    make_map("map_bad_exp", None),
                ])
                .build()
                .unwrap(),
        );

        let embedded = HintSchema {
            fields: vec![
                hint_field(
                    "list_override",
                    HintType::LargeList(Box::new(hint_field(
                        "item",
                        HintType::Ir(IrType::LargeUtf8),
                        &[("e.emb", "1"), ("e.shared", "emb")],
                    ))),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "999"),
                        ("l.emb", "1"),
                        ("l.shared", "emb"),
                    ],
                ),
                hint_field(
                    "list_bad_exp",
                    HintType::ListView(Box::new(hint_field(
                        "item",
                        HintType::Ir(IrType::Utf8View),
                        &[("e", "emb")],
                    ))),
                    &[("l", "emb")],
                ),
                hint_field(
                    "map_override",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![
                                hint_field(
                                    "key",
                                    HintType::Ir(IrType::LargeUtf8),
                                    &[("k.emb", "1")],
                                ),
                                hint_field(
                                    "value",
                                    HintType::Ir(IrType::LargeUtf8),
                                    &[("v.emb", "1")],
                                ),
                            ]),
                            &[
                                (PARQUET_FIELD_ID_META_KEY, "888"),
                                ("em.emb", "1"),
                                ("em.shared", "emb"),
                            ],
                        )),
                        true,
                    ),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "777"),
                        ("m.emb", "1"),
                        ("m.shared", "emb"),
                    ],
                ),
                hint_field(
                    "map_bad_exp",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![
                                hint_field("key", HintType::Ir(IrType::Utf8View), &[]),
                                hint_field("value", HintType::Ir(IrType::LargeUtf8), &[]),
                            ]),
                            &[("em", "emb")],
                        )),
                        true,
                    ),
                    &[("m", "emb")],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let explicit = HintSchema {
            fields: vec![
                // Explicit `List` beats embedded `LargeList`; unsupported element falls back to embedded.
                hint_field(
                    "list_override",
                    HintType::List(Box::new(hint_field(
                        "item",
                        HintType::Unsupported,
                        &[("e.leak", "bad")],
                    ))),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "998"),
                        ("l.exp", "2"),
                        ("l.shared", "exp"),
                    ],
                ),
                // Negative-length FixedSizeList is incompatible -> whole list falls back to embedded.
                hint_field(
                    "list_bad_exp",
                    HintType::FixedSizeList(
                        Box::new(hint_field("item", HintType::Ir(IrType::Utf8), &[])),
                        -1,
                    ),
                    &[("l.leak", "bad")],
                ),
                // Explicit `sorted = false` beats embedded `sorted = true`; key updates while
                // incompatible value falls back to embedded without metadata leakage.
                hint_field(
                    "map_override",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![
                                hint_field(
                                    "key",
                                    HintType::Ir(IrType::Utf8View),
                                    &[("k.exp", "2")],
                                ),
                                hint_field(
                                    "value",
                                    HintType::Ir(IrType::Int64),
                                    &[("v.leak", "bad")],
                                ),
                            ]),
                            &[
                                (PARQUET_FIELD_ID_META_KEY, "887"),
                                ("em.exp", "2"),
                                ("em.shared", "exp"),
                            ],
                        )),
                        false,
                    ),
                    &[
                        (PARQUET_FIELD_ID_META_KEY, "776"),
                        ("m.exp", "2"),
                        ("m.shared", "exp"),
                    ],
                ),
                // Malformed 1-field entries struct is incompatible -> whole map falls back to embedded.
                hint_field(
                    "map_bad_exp",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![hint_field(
                                "key",
                                HintType::Ir(IrType::Utf8),
                                &[],
                            )]),
                            &[("em.leak", "bad")],
                        )),
                        false,
                    ),
                    &[("m.leak", "bad")],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let mapping = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit),
        )
        .unwrap();
        let fields = mapping.schema().fields();

        // 1. `list_override`: explicit `List` wins, metadata layers under Thrift id 10,
        //    element falls back to embedded `LargeUtf8` under Thrift id 11 without `e.leak`.
        assert_eq!(fields[0].field_id(), Some(10));
        assert_eq!(
            fields[0].metadata().get("l.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fields[0].metadata().get("l.exp").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            fields[0].metadata().get("l.shared").map(String::as_str),
            Some("exp")
        );
        let IrType::List(elem0) = fields[0].data_type() else {
            panic!("expected List, got {:?}", fields[0].data_type());
        };
        assert_eq!(elem0.field_id(), Some(11));
        assert_eq!(elem0.data_type(), &IrType::LargeUtf8);
        assert_eq!(elem0.metadata().get("e.emb").map(String::as_str), Some("1"));
        assert_eq!(
            elem0.metadata().get("e.shared").map(String::as_str),
            Some("emb")
        );
        assert!(!elem0.metadata().contains_key("e.leak"));

        // 2. `list_bad_exp`: negative FixedSizeList ignored -> embedded `ListView(Utf8View)`.
        assert_eq!(fields[1].field_id(), Some(20));
        assert_eq!(
            fields[1].metadata().get("l").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[1].metadata().contains_key("l.leak"));
        let IrType::ListView(elem1) = fields[1].data_type() else {
            panic!("expected ListView, got {:?}", fields[1].data_type());
        };
        assert_eq!(elem1.data_type(), &IrType::Utf8View);
        assert_eq!(elem1.metadata().get("e").map(String::as_str), Some("emb"));

        // 3. `map_override`: explicit `sorted = false` wins, map & entries metadata layer under
        //    Thrift ids 30 and 31, key takes `Utf8View`, value falls back to `LargeUtf8`.
        assert_eq!(fields[2].field_id(), Some(30));
        assert_eq!(
            fields[2].metadata().get("m.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fields[2].metadata().get("m.exp").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            fields[2].metadata().get("m.shared").map(String::as_str),
            Some("exp")
        );
        let IrType::Map(map2) = fields[2].data_type() else {
            panic!("expected Map");
        };
        assert!(!map2.sorted);
        assert_eq!(
            map2.entries_meta
                .get(PARQUET_FIELD_ID_META_KEY)
                .map(String::as_str),
            Some("31")
        );
        assert_eq!(
            map2.entries_meta.get("em.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            map2.entries_meta.get("em.exp").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            map2.entries_meta.get("em.shared").map(String::as_str),
            Some("exp")
        );
        assert_eq!(map2.key.field_id(), Some(32));
        assert_eq!(map2.key.data_type(), &IrType::Utf8View);
        assert_eq!(
            map2.key.metadata().get("k.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            map2.key.metadata().get("k.exp").map(String::as_str),
            Some("2")
        );
        assert_eq!(map2.value.field_id(), Some(33));
        assert_eq!(map2.value.data_type(), &IrType::LargeUtf8);
        assert_eq!(
            map2.value.metadata().get("v.emb").map(String::as_str),
            Some("1")
        );
        assert!(!map2.value.metadata().contains_key("v.leak"));

        // 4. `map_bad_exp`: malformed map hint ignored -> falls back to embedded.
        assert_eq!(
            fields[3].metadata().get("m").map(String::as_str),
            Some("emb")
        );
        assert!(!fields[3].metadata().contains_key("m.leak"));
        let IrType::Map(map3) = fields[3].data_type() else {
            panic!("expected Map");
        };
        assert!(map3.sorted);
        assert_eq!(map3.entries_meta.get("em").map(String::as_str), Some("emb"));
        assert!(!map3.entries_meta.contains_key("em.leak"));
        assert_eq!(map3.key.data_type(), &IrType::Utf8View);
        assert_eq!(map3.value.data_type(), &IrType::LargeUtf8);
    }

    #[test]
    fn by_name_ignores_same_order_duplicates_strips_arrow_schema_and_respects_dict_ordered() {
        use crate::schema::DictKey;
        use crate::schema::read::{ARROW_SCHEMA_META_KEY, parquet_to_schema_with_hints};

        // 1. Identical-order duplicate names `[a, x, x]` at root and inside a nested struct:
        //    `ByName` must ignore both `"x"` columns as ambiguous rather than taking the
        //    positional fast path, while `Exact` embedded hints still apply positionally.
        let nested_a = PrimitiveType::builder("a", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let nested_x1 = PrimitiveType::builder("x", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let nested_x2 = PrimitiveType::builder("x", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let nested = GroupType::builder("nested")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![nested_a.into(), nested_x1.into(), nested_x2.into()])
            .build()
            .unwrap();
        let root_a = PrimitiveType::builder("a", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let root_x1 = PrimitiveType::builder("x", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let root_x2 = PrimitiveType::builder("x", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let root = GroupType::builder("root")
            .with_fields(vec![
                root_a.into(),
                root_x1.into(),
                root_x2.into(),
                nested.into(),
            ])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let mut emb_a = hint_field(
            "a",
            HintType::Ir(IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: true,
            }),
            &[("emb", "a")],
        );
        emb_a.dict_is_ordered = Some(true);
        let embedded = HintSchema {
            fields: vec![
                emb_a,
                hint_field("x", HintType::Ir(IrType::LargeUtf8), &[("emb", "x1")]),
                hint_field("x", HintType::Ir(IrType::Utf8View), &[("emb", "x2")]),
                hint_field(
                    "nested",
                    HintType::Struct(vec![
                        hint_field("a", HintType::Ir(IrType::LargeUtf8), &[("emb", "na")]),
                        hint_field("x", HintType::Ir(IrType::LargeUtf8), &[("emb", "nx1")]),
                        hint_field("x", HintType::Ir(IrType::Utf8View), &[("emb", "nx2")]),
                    ]),
                    &[("s.emb", "1")],
                ),
            ],
            metadata: BTreeMap::from([
                (ARROW_SCHEMA_META_KEY.to_owned(), "emb-ipc".to_owned()),
                ("emb.meta".to_owned(), "kept".to_owned()),
            ]),
        };

        // Explicit hint has the exact same `[a, x, x, nested]` sequence (and same
        // `[a, x, x]` inside `nested`), plus `dict_is_ordered = Some(false)` on a
        // `HintType::Ir(IrType::Dict { ordered: true, .. })` and `ARROW:schema` key.
        let mut exp_a = hint_field(
            "a",
            HintType::Ir(IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: true,
            }),
            &[("exp", "a")],
        );
        exp_a.dict_is_ordered = Some(false);
        let explicit = HintSchema {
            fields: vec![
                exp_a,
                hint_field("x", HintType::Ir(IrType::Utf8), &[("exp", "bad-x1")]),
                hint_field("x", HintType::Ir(IrType::LargeUtf8), &[("exp", "bad-x2")]),
                hint_field(
                    "nested",
                    HintType::Struct(vec![
                        hint_field("a", HintType::Ir(IrType::Utf8View), &[("exp", "na")]),
                        hint_field("x", HintType::Ir(IrType::Utf8), &[("exp", "bad-nx1")]),
                        hint_field("x", HintType::Ir(IrType::Utf8), &[("exp", "bad-nx2")]),
                    ]),
                    &[("s.exp", "2")],
                ),
            ],
            metadata: BTreeMap::from([
                (ARROW_SCHEMA_META_KEY.to_owned(), "exp-ipc".to_owned()),
                ("exp.meta".to_owned(), "added".to_owned()),
            ]),
        };

        let mapped = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit),
        )
        .unwrap();

        // `ARROW:schema` is stripped even when present inside hint metadata.
        assert!(
            !mapped
                .schema()
                .metadata()
                .contains_key(ARROW_SCHEMA_META_KEY)
        );
        assert_eq!(
            mapped
                .schema()
                .metadata()
                .get("emb.meta")
                .map(String::as_str),
            Some("kept")
        );
        assert_eq!(
            mapped
                .schema()
                .metadata()
                .get("exp.meta")
                .map(String::as_str),
            Some("added")
        );

        let fields = mapped.schema().fields();
        // `a`: explicit `dict_is_ordered = Some(false)` overrides both embedded `true`
        // and `IrType::Dict { ordered: true }`.
        assert_eq!(
            fields[0].data_type(),
            &IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: false,
            }
        );
        assert_eq!(
            fields[0].metadata().get("exp").map(String::as_str),
            Some("a")
        );

        // Both `"x"` root fields were ambiguous in `ByName` explicit hint -> fell back
        // to exact embedded hints without leaking explicit metadata.
        assert_eq!(fields[1].data_type(), &IrType::LargeUtf8);
        assert_eq!(
            fields[1].metadata().get("emb").map(String::as_str),
            Some("x1")
        );
        assert!(!fields[1].metadata().contains_key("exp"));
        assert_eq!(fields[2].data_type(), &IrType::Utf8View);
        assert_eq!(
            fields[2].metadata().get("emb").map(String::as_str),
            Some("x2")
        );
        assert!(!fields[2].metadata().contains_key("exp"));

        // Nested struct: `a` adopts explicit `Utf8View`; both `"x"` fall back to embedded.
        assert_eq!(
            fields[3].metadata().get("s.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fields[3].metadata().get("s.exp").map(String::as_str),
            Some("2")
        );
        let IrType::Struct(children) = fields[3].data_type() else {
            panic!("expected struct");
        };
        assert_eq!(children[0].data_type(), &IrType::Utf8View);
        assert_eq!(
            children[0].metadata().get("exp").map(String::as_str),
            Some("na")
        );
        assert_eq!(children[1].data_type(), &IrType::LargeUtf8);
        assert!(!children[1].metadata().contains_key("exp"));
        assert_eq!(children[2].data_type(), &IrType::Utf8View);
        assert!(!children[2].metadata().contains_key("exp"));

        // 2. Empty / disjoint nested explicit `HintType::Struct` still layers struct
        //    metadata while all children fall back to embedded hints.
        let disjoint_struct_explicit = HintSchema {
            fields: vec![hint_field(
                "nested",
                HintType::Struct(vec![]),
                &[("s.disjoint", "yes")],
            )],
            metadata: BTreeMap::new(),
        };
        let mapped_disjoint = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&disjoint_struct_explicit),
        )
        .unwrap();
        let nested_out = &mapped_disjoint.schema().fields()[3];
        assert_eq!(
            nested_out.metadata().get("s.emb").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            nested_out.metadata().get("s.disjoint").map(String::as_str),
            Some("yes")
        );
        let IrType::Struct(disjoint_children) = nested_out.data_type() else {
            panic!("expected struct");
        };
        assert_eq!(disjoint_children[0].data_type(), &IrType::LargeUtf8);
        assert_eq!(disjoint_children[1].data_type(), &IrType::LargeUtf8);
        assert_eq!(disjoint_children[2].data_type(), &IrType::Utf8View);
    }

    #[test]
    fn extension_metadata_validates_against_final_storage_for_leaves_options_and_dicts() {
        let s_view_keep = PrimitiveType::builder("view_keep", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let s_view_drop = PrimitiveType::builder("view_drop", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let s_view_only = PrimitiveType::builder("view_only", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let s_no_resurrect = PrimitiveType::builder("no_resurrect", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let ts_int96_drop = PrimitiveType::builder("ts96_drop", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let ts_int96_keep = PrimitiveType::builder("ts96_keep", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let raw_bin = PrimitiveType::builder("raw_bin", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let raw_bin_dict = PrimitiveType::builder("raw_bin_dict", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let uuid_col = PrimitiveType::builder("uuid_col", PhysicalType::FIXED_LEN_BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_length(16)
            .with_logical_type(LogicalType::Uuid)
            .build()
            .unwrap();
        let dict_unwrap = PrimitiveType::builder("dict_unwrap", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let dict_ordered = PrimitiveType::builder("dict_ordered", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let orphan_col = PrimitiveType::builder("orphan_col", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let empty_name_col = PrimitiveType::builder("empty_name_col", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();

        let root = GroupType::builder("root")
            .with_fields(vec![
                s_view_keep.into(),
                s_view_drop.into(),
                s_view_only.into(),
                s_no_resurrect.into(),
                ts_int96_drop.into(),
                ts_int96_keep.into(),
                raw_bin.into(),
                raw_bin_dict.into(),
                uuid_col.into(),
                dict_unwrap.into(),
                dict_ordered.into(),
                orphan_col.into(),
                empty_name_col.into(),
            ])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let mut emb_dict_ord = hint_field(
            "dict_ordered",
            HintType::Dict {
                key: Some(DictKey::I32),
                value: Box::new(HintType::Ir(IrType::Utf8)),
            },
            &[
                (ARROW_EXTENSION_NAME_META_KEY, "ext.dict"),
                (ARROW_EXTENSION_METADATA_META_KEY, "p-dict"),
            ],
        );
        emb_dict_ord.dict_is_ordered = Some(true);

        let embedded = HintSchema {
            fields: vec![
                hint_field(
                    "view_keep",
                    HintType::Ir(IrType::Utf8View),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.a"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "pay-a"),
                        ("u", "1"),
                    ],
                ),
                hint_field(
                    "view_drop",
                    HintType::Ir(IrType::Utf8),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.a"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "pay-a"),
                        ("u", "2"),
                    ],
                ),
                hint_field(
                    "view_only",
                    HintType::Ir(IrType::Utf8),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.a"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "pay-a"),
                        ("u", "3"),
                    ],
                ),
                hint_field(
                    "no_resurrect",
                    HintType::Ir(IrType::Utf8View),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.emb"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-emb"),
                    ],
                ),
                hint_field(
                    "ts96_drop",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Millisecond, None)),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.ts"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-ts"),
                        ("u", "5"),
                    ],
                ),
                hint_field(
                    "ts96_keep",
                    HintType::Ir(IrType::Timestamp(TimeUnit::Nanosecond, None)),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.ts"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-ts"),
                    ],
                ),
                hint_field(
                    "raw_bin",
                    HintType::Ir(IrType::Binary),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.bin"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-bin"),
                        ("u", "7"),
                    ],
                ),
                hint_field(
                    "raw_bin_dict",
                    HintType::Dict {
                        key: Some(DictKey::I32),
                        value: Box::new(HintType::Ir(IrType::Binary)),
                    },
                    &[(ARROW_EXTENSION_NAME_META_KEY, "ext.bdict")],
                ),
                hint_field(
                    "uuid_col",
                    HintType::Ir(IrType::FixedSizeBinary(16)),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "arrow.uuid"),
                        (ARROW_EXTENSION_METADATA_META_KEY, ""),
                    ],
                ),
                hint_field(
                    "dict_unwrap",
                    HintType::Dict {
                        key: None,
                        value: Box::new(HintType::Ir(IrType::Utf8)),
                    },
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.unwrap"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-unwrap"),
                        ("u", "10"),
                    ],
                ),
                emb_dict_ord,
                hint_field(
                    "orphan_col",
                    HintType::Ir(IrType::Int64),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.i64"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-i64"),
                    ],
                ),
                hint_field(
                    "empty_name_col",
                    HintType::Ir(IrType::Int64),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, ""),
                        (ARROW_EXTENSION_METADATA_META_KEY, "bad"),
                    ],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let mut exp_dict_unord = hint_field(
            "dict_ordered",
            HintType::Dict {
                key: Some(DictKey::I32),
                value: Box::new(HintType::Ir(IrType::Utf8)),
            },
            &[("u", "11")],
        );
        exp_dict_unord.dict_is_ordered = Some(false);

        let explicit = HintSchema {
            fields: vec![
                hint_field("view_keep", HintType::Ir(IrType::Utf8), &[("exp", "1")]),
                hint_field("view_drop", HintType::Ir(IrType::Utf8), &[("exp", "2")]),
                hint_field(
                    "no_resurrect",
                    HintType::Ir(IrType::Utf8),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.exp"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-exp"),
                        ("exp", "4"),
                    ],
                ),
                hint_field("uuid_col", HintType::Ir(IrType::Uuid), &[("exp", "9")]),
                exp_dict_unord,
                hint_field(
                    "orphan_col",
                    HintType::Ir(IrType::Int64),
                    &[
                        (ARROW_EXTENSION_METADATA_META_KEY, "orphan-only"),
                        ("exp", "12"),
                    ],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let options = ReadSchemaOptions {
            force_view_types: true,
            binary_as_string: true,
            int96: Some(Int96Timestamp {
                unit: TimeUnit::Nanosecond,
                timezone: None,
            }),
        };

        let mapped =
            parquet_to_schema_with_hints(&schema, None, &options, Some(&embedded), Some(&explicit))
                .unwrap();
        let fields = mapped.schema().fields();
        let ext = |idx: usize| {
            (
                fields[idx]
                    .metadata()
                    .get(ARROW_EXTENSION_NAME_META_KEY)
                    .map(String::as_str),
                fields[idx]
                    .metadata()
                    .get(ARROW_EXTENSION_METADATA_META_KEY)
                    .map(String::as_str),
            )
        };

        // 0: Utf8View (ext.a) + explicit Utf8 + force_view_types -> Utf8View keeps ext.a.
        assert_eq!(fields[0].data_type(), &IrType::Utf8View);
        assert_eq!(ext(0), (Some("ext.a"), Some("pay-a")));
        assert_eq!(fields[0].metadata().get("u").map(String::as_str), Some("1"));
        assert_eq!(
            fields[0].metadata().get("exp").map(String::as_str),
            Some("1")
        );

        // 1: Utf8 (ext.a) + explicit Utf8 + force_view_types -> Utf8View drops ext.a.
        assert_eq!(fields[1].data_type(), &IrType::Utf8View);
        assert_eq!(ext(1), (None, None));
        assert_eq!(fields[1].metadata().get("u").map(String::as_str), Some("2"));

        // 2: Utf8 (ext.a) + no explicit + force_view_types -> Utf8View drops ext.a.
        assert_eq!(fields[2].data_type(), &IrType::Utf8View);
        assert_eq!(ext(2), (None, None));
        assert_eq!(fields[2].metadata().get("u").map(String::as_str), Some("3"));

        // 3: Utf8View (ext.emb) + explicit Utf8 (ext.exp) + force_view_types -> drops ext.exp,
        //    never resurrects ext.emb.
        assert_eq!(fields[3].data_type(), &IrType::Utf8View);
        assert_eq!(ext(3), (None, None));
        assert_eq!(
            fields[3].metadata().get("exp").map(String::as_str),
            Some("4")
        );

        // 4: INT96 embedded Timestamp(ms) + int96 override ns -> drops ext.ts.
        assert_eq!(
            fields[4].data_type(),
            &IrType::Timestamp(TimeUnit::Nanosecond, None)
        );
        assert_eq!(ext(4), (None, None));
        assert_eq!(fields[4].metadata().get("u").map(String::as_str), Some("5"));

        // 5: INT96 embedded Timestamp(ns) + int96 override ns -> keeps ext.ts.
        assert_eq!(
            fields[5].data_type(),
            &IrType::Timestamp(TimeUnit::Nanosecond, None)
        );
        assert_eq!(ext(5), (Some("ext.ts"), Some("p-ts")));

        // 6: Unannotated BYTE_ARRAY Binary (ext.bin) + binary_as_string + force_view_types -> drops ext.bin.
        assert_eq!(fields[6].data_type(), &IrType::Utf8View);
        assert_eq!(ext(6), (None, None));
        assert_eq!(fields[6].metadata().get("u").map(String::as_str), Some("7"));

        // 7: Unannotated BYTE_ARRAY Dict(I32, Binary) + binary_as_string -> Dict(I32, Utf8) drops ext.bdict.
        assert_eq!(
            fields[7].data_type(),
            &IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: false,
            }
        );
        assert_eq!(ext(7), (None, None));

        // 8: UUID column FixedSizeBinary(16) (arrow.uuid) + explicit IrType::Uuid -> keeps arrow.uuid.
        assert_eq!(fields[8].data_type(), &IrType::Uuid);
        assert_eq!(ext(8), (Some("arrow.uuid"), Some("")));
        assert_eq!(
            fields[8].metadata().get("exp").map(String::as_str),
            Some("9")
        );

        // 9: Dictionary hint with unsupported key falls back to Utf8 -> drops ext.unwrap.
        assert_eq!(fields[9].data_type(), &IrType::Utf8View);
        assert_eq!(ext(9), (None, None));
        assert_eq!(
            fields[9].metadata().get("u").map(String::as_str),
            Some("10")
        );

        // 10: Dictionary ordered flag change does not alter Arrow storage -> keeps ext.dict.
        assert_eq!(
            fields[10].data_type(),
            &IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: false,
            }
        );
        assert_eq!(ext(10), (Some("ext.dict"), Some("p-dict")));
        assert_eq!(
            fields[10].metadata().get("u").map(String::as_str),
            Some("11")
        );

        // 11: Orphan ARROW:extension:metadata in explicit is ignored; embedded ext.i64 survives.
        assert_eq!(ext(11), (Some("ext.i64"), Some("p-i64")));
        assert_eq!(
            fields[11].metadata().get("exp").map(String::as_str),
            Some("12")
        );

        // 12: Empty ARROW:extension:name and its payload are ignored.
        assert_eq!(ext(12), (None, None));
    }

    #[test]
    fn extension_metadata_validates_nested_containers_map_sorted_and_partial_projection() {
        let mk_str = |name: &str| {
            PrimitiveType::builder(name, PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::String)
                .build()
                .unwrap()
        };
        let mk_i32 = |name: &str| {
            PrimitiveType::builder(name, PhysicalType::INT32)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap()
        };

        let pt = GroupType::builder("pt")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![mk_i32("x").into(), mk_i32("y").into()])
            .build()
            .unwrap();

        let inner = GroupType::builder("a")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![mk_i32("p").into(), mk_i32("q").into()])
            .build()
            .unwrap();
        let outer = GroupType::builder("outer")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![inner.into(), mk_i32("b").into()])
            .build()
            .unwrap();

        let list_elem_struct = GroupType::builder("element")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![mk_str("s").into(), mk_i32("n").into()])
            .build()
            .unwrap();
        let list_rep = GroupType::builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![list_elem_struct.into()])
            .build()
            .unwrap();
        let list_col = GroupType::builder("items")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::List)
            .with_fields(vec![list_rep.into()])
            .build()
            .unwrap();

        let map_key = PrimitiveType::builder("key", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let map_val_struct = GroupType::builder("value")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![mk_i32("v1").into(), mk_i32("v2").into()])
            .build()
            .unwrap();
        let map_kv = GroupType::builder("key_value")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![map_key.into(), map_val_struct.into()])
            .build()
            .unwrap();
        let map_col = GroupType::builder("m")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::Map)
            .with_fields(vec![map_kv.into()])
            .build()
            .unwrap();

        let root = GroupType::builder("root")
            .with_fields(vec![
                pt.into(),
                outer.into(),
                list_col.into(),
                map_col.into(),
            ])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let embedded = HintSchema {
            fields: vec![
                hint_field(
                    "pt",
                    HintType::Struct(vec![
                        hint_field("x", HintType::Ir(IrType::Int32), &[]),
                        hint_field("y", HintType::Ir(IrType::Int32), &[]),
                    ]),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.pt"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-pt"),
                        ("pt.keep", "yes"),
                    ],
                ),
                hint_field(
                    "outer",
                    HintType::Struct(vec![
                        hint_field(
                            "a",
                            HintType::Struct(vec![
                                hint_field("p", HintType::Ir(IrType::Int32), &[]),
                                hint_field("q", HintType::Ir(IrType::Int32), &[]),
                            ]),
                            &[
                                (ARROW_EXTENSION_NAME_META_KEY, "ext.inner"),
                                ("inner.keep", "yes"),
                            ],
                        ),
                        hint_field("b", HintType::Ir(IrType::Int32), &[]),
                    ]),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.outer"),
                        ("outer.keep", "yes"),
                    ],
                ),
                hint_field(
                    "items",
                    HintType::List(Box::new(hint_field(
                        "item",
                        HintType::Struct(vec![
                            hint_field("s", HintType::Ir(IrType::Utf8View), &[]),
                            hint_field("n", HintType::Ir(IrType::Int32), &[]),
                        ]),
                        &[
                            (ARROW_EXTENSION_NAME_META_KEY, "ext.elem"),
                            ("elem.keep", "yes"),
                        ],
                    ))),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.list"),
                        ("list.keep", "yes"),
                    ],
                ),
                hint_field(
                    "m",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![
                                hint_field("key", HintType::Ir(IrType::Utf8), &[]),
                                hint_field(
                                    "value",
                                    HintType::Struct(vec![
                                        hint_field("v1", HintType::Ir(IrType::Int32), &[]),
                                        hint_field("v2", HintType::Ir(IrType::Int32), &[]),
                                    ]),
                                    &[
                                        (ARROW_EXTENSION_NAME_META_KEY, "ext.val"),
                                        ("val.keep", "yes"),
                                    ],
                                ),
                            ]),
                            &[
                                (ARROW_EXTENSION_NAME_META_KEY, "ext.entries"),
                                ("entries.keep", "yes"),
                            ],
                        )),
                        false,
                    ),
                    &[
                        (ARROW_EXTENSION_NAME_META_KEY, "ext.map"),
                        (ARROW_EXTENSION_METADATA_META_KEY, "p-map"),
                        ("map.keep", "yes"),
                    ],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        // 1. Explicit hint changes Map sorted false -> true, adds extra field z to `pt`,
        //    and sets `items.item.s` to `Utf8` while `force_view_types` forces `Utf8View`.
        //    Also test that explicit Map sorted change drops ONLY Map extension and keeps entries extension!
        let explicit = HintSchema {
            fields: vec![
                hint_field(
                    "pt",
                    HintType::Struct(vec![
                        hint_field("x", HintType::Ir(IrType::Int32), &[]),
                        hint_field("y", HintType::Ir(IrType::Int32), &[]),
                        hint_field("z", HintType::Ir(IrType::Int32), &[]),
                    ]),
                    &[],
                ),
                hint_field(
                    "items",
                    HintType::List(Box::new(hint_field(
                        "item",
                        HintType::Struct(vec![
                            hint_field("s", HintType::Ir(IrType::Utf8), &[]),
                            hint_field("n", HintType::Ir(IrType::Int32), &[]),
                        ]),
                        &[],
                    ))),
                    &[],
                ),
                hint_field(
                    "m",
                    HintType::Map(
                        Box::new(hint_field(
                            "entries",
                            HintType::Struct(vec![
                                hint_field("key", HintType::Ir(IrType::Utf8View), &[]),
                                hint_field(
                                    "value",
                                    HintType::Struct(vec![
                                        hint_field("v1", HintType::Ir(IrType::Int32), &[]),
                                        hint_field("v2", HintType::Ir(IrType::Int32), &[]),
                                    ]),
                                    &[],
                                ),
                            ]),
                            &[],
                        )),
                        true,
                    ),
                    &[],
                ),
            ],
            metadata: BTreeMap::new(),
        };

        let opts_view = ReadSchemaOptions {
            force_view_types: true,
            ..ReadSchemaOptions::default()
        };
        let mapped = parquet_to_schema_with_hints(
            &schema,
            None,
            &opts_view,
            Some(&embedded),
            Some(&explicit),
        )
        .unwrap();

        // `pt`: explicit had no extension and children matched; embedded `ext.pt` survives.
        assert_eq!(
            mapped.schema().fields()[0]
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.pt")
        );
        // `items`: embedded declared `List<Struct<s: Utf8View, n: Int32>>`; final matches -> keeps ext.list + ext.elem!
        assert_eq!(
            mapped.schema().fields()[2]
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.list")
        );
        let IrType::List(item_f) = mapped.schema().fields()[2].data_type() else {
            panic!("expected List");
        };
        assert_eq!(
            item_f
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.elem")
        );

        // Now test Map `sorted` change alone (with force_view_types=false so key stays Utf8):
        // Map's own ext.map must be dropped while entries' ext.entries and value's ext.val survive.
        let explicit_sorted_only = HintSchema {
            fields: vec![hint_field(
                "m",
                HintType::Map(
                    Box::new(hint_field(
                        "entries",
                        HintType::Struct(vec![
                            hint_field("key", HintType::Ir(IrType::Utf8), &[]),
                            hint_field(
                                "value",
                                HintType::Struct(vec![
                                    hint_field("v1", HintType::Ir(IrType::Int32), &[]),
                                    hint_field("v2", HintType::Ir(IrType::Int32), &[]),
                                ]),
                                &[],
                            ),
                        ]),
                        &[],
                    )),
                    true,
                ),
                &[],
            )],
            metadata: BTreeMap::new(),
        };
        let mapped_sorted = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit_sorted_only),
        )
        .unwrap();
        let m_field = &mapped_sorted.schema().fields()[3];
        assert!(
            !m_field
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert!(
            !m_field
                .metadata()
                .contains_key(ARROW_EXTENSION_METADATA_META_KEY)
        );
        assert_eq!(
            m_field.metadata().get("map.keep").map(String::as_str),
            Some("yes")
        );
        let IrType::Map(m_ir) = m_field.data_type() else {
            panic!("expected Map");
        };
        assert!(m_ir.sorted);
        assert_eq!(
            m_ir.entries_meta
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.entries")
        );
        assert_eq!(
            m_ir.value
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.val")
        );

        // Explicit superset Struct declaring `ext.pt3` must drop `ext.pt3` and NOT resurrect `ext.pt`.
        let explicit_superset_ext = HintSchema {
            fields: vec![hint_field(
                "pt",
                HintType::Struct(vec![
                    hint_field("x", HintType::Ir(IrType::Int32), &[]),
                    hint_field("y", HintType::Ir(IrType::Int32), &[]),
                    hint_field("z", HintType::Ir(IrType::Int32), &[]),
                ]),
                &[(ARROW_EXTENSION_NAME_META_KEY, "ext.pt3")],
            )],
            metadata: BTreeMap::new(),
        };
        let mapped_super = parquet_to_schema_with_hints(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit_superset_ext),
        )
        .unwrap();
        assert!(
            !mapped_super.schema().fields()[0]
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert!(
            !mapped_super.schema().fields()[0]
                .metadata()
                .contains_key(ARROW_EXTENSION_METADATA_META_KEY)
        );

        // 2. Partial projection via `project_leaves`:
        // Leaves: 0=pt.x, 1=pt.y, 2=outer.a.p, 3=outer.a.q, 4=outer.b,
        //         5=items.s, 6=items.n, 7=m.key, 8=m.v1, 9=m.v2.
        let full = parquet_to_schema(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
        )
        .unwrap();

        // Full selection of `pt` keeps `ext.pt`; partial selection `[pt.x]` drops `ext.pt` and keeps `pt.keep`.
        let pt_full = full.project_leaves(&[0, 1]).unwrap();
        assert_eq!(
            pt_full.schema().fields()[0]
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.pt")
        );
        let pt_part = full.project_leaves(&[0]).unwrap();
        assert!(
            !pt_part.schema().fields()[0]
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert!(
            !pt_part.schema().fields()[0]
                .metadata()
                .contains_key(ARROW_EXTENSION_METADATA_META_KEY)
        );
        assert_eq!(
            pt_part.schema().fields()[0]
                .metadata()
                .get("pt.keep")
                .map(String::as_str),
            Some("yes")
        );

        // Selecting `[outer.a.p, outer.b]` keeps both outer children present, but `a` narrowed ->
        // both `a` and `outer` lose their extensions while keeping user metadata.
        let outer_part = full.project_leaves(&[2, 4]).unwrap();
        let outer_f = &outer_part.schema().fields()[0];
        assert!(
            !outer_f
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            outer_f.metadata().get("outer.keep").map(String::as_str),
            Some("yes")
        );
        let IrType::Struct(outer_kids) = outer_f.data_type() else {
            panic!("expected Struct");
        };
        assert!(
            !outer_kids[0]
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            outer_kids[0]
                .metadata()
                .get("inner.keep")
                .map(String::as_str),
            Some("yes")
        );

        // Selecting `[items.s]` narrows list element struct -> drops both `ext.elem` and `ext.list`.
        let list_part = full.project_leaves(&[5]).unwrap();
        let list_f = &list_part.schema().fields()[0];
        assert!(
            !list_f
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            list_f.metadata().get("list.keep").map(String::as_str),
            Some("yes")
        );
        let IrType::List(list_elem_f) = list_f.data_type() else {
            panic!("expected List");
        };
        assert!(
            !list_elem_f
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            list_elem_f.metadata().get("elem.keep").map(String::as_str),
            Some("yes")
        );

        // Selecting ONLY `m.key` keeps the entire map value intact -> keeps ext.map, ext.entries, ext.val.
        let map_key_only = full.project_leaves(&[7]).unwrap();
        let mk_f = &map_key_only.schema().fields()[0];
        assert_eq!(
            mk_f.metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.map")
        );
        let IrType::Map(mk_ir) = mk_f.data_type() else {
            panic!("expected Map");
        };
        assert_eq!(
            mk_ir
                .entries_meta
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.entries")
        );
        assert_eq!(
            mk_ir
                .value
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("ext.val")
        );

        // Selecting `[m.v1]` narrows map value struct -> drops ext.val, ext.entries, ext.map.
        let map_val_part = full.project_leaves(&[8]).unwrap();
        let mv_f = &map_val_part.schema().fields()[0];
        assert!(!mv_f.metadata().contains_key(ARROW_EXTENSION_NAME_META_KEY));
        assert_eq!(
            mv_f.metadata().get("map.keep").map(String::as_str),
            Some("yes")
        );
        let IrType::Map(mv_ir) = mv_f.data_type() else {
            panic!("expected Map");
        };
        assert!(
            !mv_ir
                .entries_meta
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            mv_ir.entries_meta.get("entries.keep").map(String::as_str),
            Some("yes")
        );
        assert!(
            !mv_ir
                .value
                .metadata()
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            mv_ir.value.metadata().get("val.keep").map(String::as_str),
            Some("yes")
        );
    }

    #[test]
    fn map_entry_key_value_names_gate_entries_and_map_extensions() {
        let map_key = PrimitiveType::builder("key", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::String)
            .build()
            .unwrap();
        let map_val = PrimitiveType::builder("value", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let map_kv = GroupType::builder("key_value")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![map_key.into(), map_val.into()])
            .build()
            .unwrap();
        let map_group = GroupType::builder("m")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::Map)
            .with_fields(vec![map_kv.into()])
            .build()
            .unwrap();
        let root = GroupType::builder("root")
            .with_fields(vec![map_group.into()])
            .build()
            .unwrap();
        let pq_schema = SchemaDescriptor::new(root);

        let make_map_hint = |entries_name: &str,
                             key_name: &str,
                             val_name: &str,
                             key_ty: IrType,
                             map_ext: Option<&str>,
                             entries_ext: Option<&str>,
                             key_ext: Option<&str>,
                             tag: &str| {
            let mut map_meta = vec![("map.tag", tag)];
            if let Some(ext) = map_ext {
                map_meta.push((ARROW_EXTENSION_NAME_META_KEY, ext));
                map_meta.push((ARROW_EXTENSION_METADATA_META_KEY, "pmap"));
            }
            let mut entries_meta = vec![("entries.tag", tag)];
            if let Some(ext) = entries_ext {
                entries_meta.push((ARROW_EXTENSION_NAME_META_KEY, ext));
                entries_meta.push((ARROW_EXTENSION_METADATA_META_KEY, "pent"));
            }
            let mut key_meta = vec![("key.tag", tag)];
            if let Some(ext) = key_ext {
                key_meta.push((ARROW_EXTENSION_NAME_META_KEY, ext));
                key_meta.push((ARROW_EXTENSION_METADATA_META_KEY, "pkey"));
            }
            HintSchema {
                fields: vec![hint_field(
                    "m",
                    HintType::Map(
                        Box::new(hint_field(
                            entries_name,
                            HintType::Struct(vec![
                                hint_field(key_name, HintType::Ir(key_ty), &key_meta),
                                hint_field(val_name, HintType::Ir(IrType::Int64), &[]),
                            ]),
                            &entries_meta,
                        )),
                        false,
                    ),
                    &map_meta,
                )],
                metadata: BTreeMap::new(),
            }
        };

        // 1. Matching `key`/`value` names preserve both entries and map extensions even when the
        //    entries slot itself uses Arrow's `"entries"` name vs Parquet's `"key_value"`.
        let embedded = make_map_hint(
            "entries",
            "key",
            "value",
            IrType::Utf8,
            Some("emb.map"),
            Some("emb.pair"),
            Some("emb.key"),
            "emb",
        );
        let mapped = parquet_to_schema_with_hints(
            &pq_schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            None,
        )
        .unwrap();
        let f = &mapped.schema().fields()[0];
        assert_eq!(
            f.metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.map")
        );
        let IrType::Map(ir_map) = f.data_type() else {
            panic!("expected Map");
        };
        assert_eq!(
            ir_map
                .entries_meta
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.pair")
        );
        assert_eq!(
            ir_map
                .key
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.key")
        );

        // 2. Explicit hint with custom key/value names and explicit extensions drops the explicit
        //    entries/map extensions without resurrecting embedded extensions, while still applying
        //    the key's own type/extension and merging general metadata.
        let explicit_renamed_ext = make_map_hint(
            "entries",
            "custom_key",
            "custom_value",
            IrType::Utf8View,
            Some("exp.map"),
            Some("exp.pair"),
            Some("exp.key"),
            "exp",
        );
        let mapped = parquet_to_schema_with_hints(
            &pq_schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit_renamed_ext),
        )
        .unwrap();
        let f = &mapped.schema().fields()[0];
        assert!(!f.metadata().contains_key(ARROW_EXTENSION_NAME_META_KEY));
        assert!(!f.metadata().contains_key(ARROW_EXTENSION_METADATA_META_KEY));
        assert_eq!(f.metadata().get("map.tag").map(String::as_str), Some("exp"));
        let IrType::Map(ir_map) = f.data_type() else {
            panic!("expected Map");
        };
        assert!(
            !ir_map
                .entries_meta
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert!(
            !ir_map
                .entries_meta
                .contains_key(ARROW_EXTENSION_METADATA_META_KEY)
        );
        assert_eq!(
            ir_map.entries_meta.get("entries.tag").map(String::as_str),
            Some("exp")
        );
        assert_eq!(ir_map.key.name(), "key");
        assert_eq!(ir_map.value.name(), "value");
        assert_eq!(ir_map.key.data_type(), &IrType::Utf8View);
        assert_eq!(
            ir_map
                .key
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("exp.key")
        );

        // 3. Explicit hint with custom key/value names and NO explicit container extension keeps
        //    compatible embedded entries/map extensions when key/value storage types stay unchanged.
        let explicit_renamed_plain = make_map_hint(
            "entries",
            "custom_key",
            "custom_value",
            IrType::Utf8,
            None,
            None,
            None,
            "plain",
        );
        let mapped = parquet_to_schema_with_hints(
            &pq_schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded),
            Some(&explicit_renamed_plain),
        )
        .unwrap();
        let f = &mapped.schema().fields()[0];
        assert_eq!(
            f.metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.map")
        );
        let IrType::Map(ir_map) = f.data_type() else {
            panic!("expected Map");
        };
        assert_eq!(
            ir_map
                .entries_meta
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.pair")
        );

        // 4. Embedded-only hint whose key/value names differ from Parquet's drops embedded
        //    entries/map extensions while keeping leaf key extension and general metadata.
        let embedded_renamed = make_map_hint(
            "entries",
            "key",
            "custom_value",
            IrType::Utf8,
            Some("emb.map"),
            Some("emb.pair"),
            Some("emb.key"),
            "emb2",
        );
        let mapped = parquet_to_schema_with_hints(
            &pq_schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&embedded_renamed),
            None,
        )
        .unwrap();
        let f = &mapped.schema().fields()[0];
        assert!(!f.metadata().contains_key(ARROW_EXTENSION_NAME_META_KEY));
        assert_eq!(
            f.metadata().get("map.tag").map(String::as_str),
            Some("emb2")
        );
        let IrType::Map(ir_map) = f.data_type() else {
            panic!("expected Map");
        };
        assert!(
            !ir_map
                .entries_meta
                .contains_key(ARROW_EXTENSION_NAME_META_KEY)
        );
        assert_eq!(
            ir_map
                .key
                .metadata()
                .get(ARROW_EXTENSION_NAME_META_KEY)
                .map(String::as_str),
            Some("emb.key")
        );
    }
}
