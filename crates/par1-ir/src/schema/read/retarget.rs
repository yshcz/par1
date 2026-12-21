//! Changing the types of a default [`ParquetField`] tree: to the
//! types a schema hint or the mapping options choose
//! ([`apply_hints`]), or to the types of a requested schema
//! ([`retarget_fields`]). Neither changes the structure or the levels.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::schema::{
    ADJUSTED_TO_UTC_META_KEY, IrField, IrMap, IrType, PARQUET_FIELD_ID_META_KEY,
    time_adjusted_to_utc,
};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::PhysicalType;

use super::primitive::{
    accepts, binary_as_string, default_type, hinted_type, is_unannotated_binary, lossy,
    time_utc_flag, view_type,
};
use super::{
    FieldMatching, HintField, HintType, ParquetField, ParquetFieldKind, ReadSchemaOptions,
};

/// The schema's leaves and the options, for both passes.
pub(super) struct Context<'a> {
    pub(super) columns: &'a [Arc<ColumnDescriptor>],
    pub(super) options: &'a ReadSchemaOptions,
}

impl Context<'_> {
    fn column(&self, leaf: usize) -> Result<&ColumnDescriptor> {
        self.columns.get(leaf).map(Arc::as_ref).ok_or_else(|| {
            ParquetError::general_fmt(format_args!(
                "The assembly tree contains leaf {leaf}, which is absent from the schema"
            ))
        })
    }
}

/// Whether `hints` name `nodes` one by one, in order.
fn same_names(nodes: &[ParquetField], hints: &[HintField]) -> bool {
    nodes.len() == hints.len()
        && nodes
            .iter()
            .zip(hints.iter())
            .all(|(node, hint)| node.field().name() == hint.name)
}

/// Merges field metadata from `hint` underneath `base`'s own metadata so
/// authoritative Parquet metadata (such as Thrift `PARQUET:field_id`) takes
/// precedence on collision and is never erased when omitted from `hint`.
fn merge_metadata(
    base: &BTreeMap<String, String>,
    hint: Option<&BTreeMap<String, String>>,
) -> BTreeMap<String, String> {
    let Some(hint) = hint else {
        return base.clone();
    };
    let mut metadata = hint.clone();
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

/// `base` with type `data_type`, and the metadata of `hint` merged underneath
/// `base`'s own metadata when there is one.
fn rebuild(base: &IrField, data_type: IrType, hint: Option<&HintField>) -> IrField {
    let metadata = merge_metadata(base.metadata(), hint.map(|hint| &hint.metadata));
    IrField::new(base.name(), data_type, base.is_nullable()).with_metadata(metadata)
}

fn resolve_leaf_hint(
    default: &IrType,
    physical: PhysicalType,
    mut hint: &HintType,
    ordered: bool,
) -> IrType {
    loop {
        match hint {
            HintType::Ir(ty) => {
                let mut resolved = hinted_type(default, physical, ty);
                if ordered && let IrType::Dict { ordered: flag, .. } = &mut resolved {
                    *flag = true;
                }
                return resolved;
            }
            HintType::Dict { key, value } => {
                if let Some(key) = key
                    && let HintType::Ir(val_ty) = value.as_ref()
                {
                    let candidate = IrType::Dict {
                        key: *key,
                        value: Box::new(val_ty.clone()),
                        ordered,
                    };
                    if accepts(default, physical, &candidate) {
                        return candidate;
                    }
                }
                hint = value;
            }
            _ => return default.clone(),
        }
    }
}

/// The fields of the root with the hints of an embedded schema's `hints`,
/// which apply only when they name the fields one by one, and the options.
pub(super) fn apply_hints(
    nodes: &[ParquetField],
    hints: Option<&[HintField]>,
    context: &Context<'_>,
) -> Result<Vec<ParquetField>> {
    let hints = hints.filter(|hints| same_names(nodes, hints));
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| apply_hint(node, hints.and_then(|h| h.get(i)), context))
        .collect()
}

/// `node` with the types `hint` asks for where they are accepted.
///
/// A hint whose shape does not fit the node (a struct of other fields, a
/// list hint for a struct, ...) is ignored, with the hints below it.
fn apply_hint_primitive(
    node: &ParquetField,
    leaf: usize,
    hint: Option<&HintField>,
    context: &Context<'_>,
) -> Result<ParquetField> {
    let base = node.field();
    let primitive = context.column(leaf)?.primitive();
    let physical = primitive.physical_type();
    let options = context.options;
    let mut data_type = match (&options.int96, physical) {
        (Some(int96), PhysicalType::INT96) => IrType::Timestamp(int96.unit, int96.timezone.clone()),
        _ => match hint {
            Some(hint) => resolve_leaf_hint(
                base.data_type(),
                physical,
                &hint.data_type,
                hint.dict_is_ordered.unwrap_or(false),
            ),
            None => base.data_type().clone(),
        },
    };
    if options.binary_as_string && is_unannotated_binary(primitive) {
        data_type = binary_as_string(data_type);
    }
    if options.force_view_types {
        data_type = view_type(data_type);
    }
    let leaf_lossy = lossy(base.data_type(), physical, &data_type);
    let mut field = rebuild(base, data_type, hint);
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
    Ok(ParquetField::new(
        field,
        node.rep_level(),
        node.def_level(),
        node.nullable(),
        node.kind().clone(),
    )
    .with_lossy(leaf_lossy))
}

fn apply_hint(
    root: &ParquetField,
    root_hint: Option<&HintField>,
    context: &Context<'_>,
) -> Result<ParquetField> {
    enum Step<'a> {
        Enter(&'a ParquetField, Option<&'a HintField>),
        Struct(&'a ParquetField, Option<&'a HintField>, usize),
        List(&'a ParquetField, Option<&'a HintField>),
        Map(
            &'a ParquetField,
            Option<&'a HintField>,
            Option<&'a HintField>,
            bool,
        ),
    }
    let mut stack = vec![Step::Enter(root, root_hint)];
    let mut out: Vec<ParquetField> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node, hint) => match node.kind() {
                ParquetFieldKind::Primitive { leaf } => {
                    out.push(apply_hint_primitive(node, *leaf, hint, context)?);
                }
                ParquetFieldKind::Struct { children } => {
                    let hints = match hint.map(|h| &h.data_type) {
                        Some(HintType::Struct(hints)) if same_names(children, hints) => Some(hints),
                        _ => None,
                    };
                    let matched = hint.filter(|_| hints.is_some());
                    stack.push(Step::Struct(node, matched, children.len()));
                    for (i, child) in children.iter().enumerate().rev() {
                        stack.push(Step::Enter(child, hints.and_then(|h| h.get(i))));
                    }
                }
                ParquetFieldKind::List { element } => {
                    let (matched, element_hint) = match hint.map(|h| (h, &h.data_type)) {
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
                    };
                    stack.push(Step::List(node, matched));
                    stack.push(Step::Enter(element, element_hint));
                }
                ParquetFieldKind::Map { key, value } => {
                    let IrType::Map(_) = node.field().data_type() else {
                        return Err(ParquetError::general_fmt(format_args!(
                            "The assembly tree has a map '{}' of type {}",
                            node.field().name(),
                            node.field().data_type()
                        )));
                    };
                    let (matched, entries_hint, sorted, key_hint, value_hint) = match hint
                        .map(|h| (h, &h.data_type))
                    {
                        Some((hint, HintType::Map(entries, sorted))) => match &entries.data_type {
                            HintType::Struct(kv) if kv.len() == 2 => (
                                Some(hint),
                                Some(entries.as_ref()),
                                *sorted,
                                kv.first(),
                                kv.get(1),
                            ),
                            _ => (None, None, false, None, None),
                        },
                        _ => (None, None, false, None, None),
                    };
                    stack.push(Step::Map(node, matched, entries_hint, sorted));
                    stack.push(Step::Enter(value, value_hint));
                    stack.push(Step::Enter(key, key_hint));
                }
            },
            Step::Struct(node, hint, count) => {
                let start = out.len() - count;
                let children = out.split_off(start);
                let fields = children.iter().map(|c| c.field().clone()).collect();
                out.push(ParquetField::new(
                    rebuild(node.field(), IrType::Struct(fields), hint),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Struct { children },
                ));
            }
            Step::List(node, hint) => {
                let element = out.pop().expect("list element processed");
                let item = Box::new(element.field().clone());
                let data_type = match hint.map(|h| &h.data_type) {
                    Some(HintType::LargeList(_)) => IrType::LargeList(item),
                    Some(HintType::ListView(_)) => IrType::ListView(item),
                    Some(HintType::LargeListView(_)) => IrType::LargeListView(item),
                    Some(HintType::FixedSizeList(_, size)) => {
                        IrType::FixedSizeList(item, *size as u32)
                    }
                    _ => IrType::List(item),
                };
                out.push(ParquetField::new(
                    rebuild(node.field(), data_type, hint),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::List {
                        element: Box::new(element),
                    },
                ));
            }
            Step::Map(node, hint, entries_hint, sorted) => {
                let value = out.pop().expect("map value processed");
                let key = out.pop().expect("map key processed");
                let IrType::Map(base_map) = node.field().data_type() else {
                    unreachable!("checked on enter");
                };
                let entries_meta =
                    merge_metadata(&base_map.entries_meta, entries_hint.map(|h| &h.metadata));
                let next_map = IrMap::new(
                    base_map.entries_name.clone(),
                    key.field().clone(),
                    value.field().clone(),
                    sorted,
                )
                .with_entries_meta(entries_meta);
                out.push(ParquetField::new(
                    rebuild(node.field(), IrType::Map(Box::new(next_map)), hint),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Map {
                        key: Box::new(key),
                        value: Box::new(value),
                    },
                ));
            }
        }
    }
    Ok(out.pop().expect("root node processed"))
}

fn invalid(message: String) -> ParquetError {
    ParquetError::invalid_input(message)
}

/// The field id in `field`'s `PARQUET:field_id` metadata.
fn field_id(field: &IrField) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)?
        .trim()
        .parse()
        .ok()
}

/// Where the nodes of one struct level are, by what requested fields match:
/// the node of each name or field id, `None` when several have it.
enum NodeIndex<'a> {
    Name(HashMap<&'a str, Option<usize>>),
    FieldId(HashMap<i32, Option<usize>>),
    Position(usize),
}

impl<'a> NodeIndex<'a> {
    fn new(nodes: &'a [ParquetField], matching: FieldMatching) -> Self {
        fn insert<K: Eq + std::hash::Hash>(map: &mut HashMap<K, Option<usize>>, key: K, i: usize) {
            map.entry(key)
                .and_modify(|found| *found = None)
                .or_insert(Some(i));
        }
        match matching {
            FieldMatching::Name => {
                let mut map = HashMap::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    insert(&mut map, node.field().name(), i);
                }
                Self::Name(map)
            }
            FieldMatching::FieldId => {
                let mut map = HashMap::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    if let Some(id) = field_id(node.field()) {
                        insert(&mut map, id, i);
                    }
                }
                Self::FieldId(map)
            }
            FieldMatching::Position => Self::Position(nodes.len()),
        }
    }

    /// The node `requested`, at `position` among the requested fields,
    /// matches; `None` when none does. Errors when several do, or when it
    /// has no field id to match by.
    fn find(&self, requested: &IrField, position: usize, place: &str) -> Result<Option<usize>> {
        let several = |what: String| {
            invalid(format!(
                "Requested field '{}'{what} matches several fields of {place}",
                requested.name()
            ))
        };
        match self {
            Self::Name(map) => match map.get(requested.name()) {
                Some(None) => Err(several(String::new())),
                found => Ok(found.copied().flatten()),
            },
            Self::FieldId(map) => {
                let Some(id) = field_id(requested) else {
                    return Err(invalid(format!(
                        "Requested field '{}' has no {PARQUET_FIELD_ID_META_KEY} to match",
                        requested.name()
                    )));
                };
                match map.get(&id) {
                    Some(None) => Err(several(format!(" (field id {id})"))),
                    found => Ok(found.copied().flatten()),
                }
            }
            Self::Position(len) => Ok((position < *len).then_some(position)),
        }
    }
}

fn match_struct_level<'a>(
    nodes: &'a [ParquetField],
    requested: &'a [IrField],
    matching: FieldMatching,
    path: &str,
) -> Result<Vec<(&'a ParquetField, &'a IrField, String)>> {
    let mut used = vec![false; nodes.len()];
    let place = if path.is_empty() {
        "the Parquet schema".to_string()
    } else {
        format!("Parquet group '{path}'")
    };
    let index = NodeIndex::new(nodes, matching);
    let mut matched = Vec::with_capacity(requested.len());
    for (position, req) in requested.iter().enumerate() {
        let found = index.find(req, position, &place)?;
        let Some((node, used)) = found.and_then(|i| nodes.get(i).zip(used.get_mut(i))) else {
            return Err(invalid(format!(
                "Requested field '{}' matches no field of {place} (by {})",
                req.name(),
                matching.describe()
            )));
        };
        if std::mem::replace(used, true) {
            return Err(invalid(format!(
                "Requested field '{}' matches field '{}' of {place}, matched already",
                req.name(),
                node.field().name()
            )));
        }
        let child_path = if path.is_empty() {
            node.field().name().to_owned()
        } else {
            format!("{path}.{}", node.field().name())
        };
        matched.push((node, req, child_path));
    }
    Ok(matched)
}

/// The nodes `requested` asks for, in its order, matched by `matching`
/// among `nodes`, the children of `path` (empty for the root).
pub(super) fn retarget_fields(
    nodes: &[ParquetField],
    requested: &[IrField],
    matching: FieldMatching,
    context: &Context<'_>,
    path: &str,
) -> Result<Vec<ParquetField>> {
    enum Step<'a> {
        Enter(&'a ParquetField, &'a IrField, String),
        Struct(&'a ParquetField, &'a IrField, usize),
        List(&'a ParquetField, &'a IrField),
        Map(&'a ParquetField, &'a IrField),
    }
    let root_pairs = match_struct_level(nodes, requested, matching, path)?;
    let root_count = root_pairs.len();
    let mut stack: Vec<Step<'_>> = root_pairs
        .into_iter()
        .rev()
        .map(|(n, r, p)| Step::Enter(n, r, p))
        .collect();
    let mut out: Vec<ParquetField> = Vec::with_capacity(root_count);

    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node, req, cur_path) => {
                if !req.is_nullable() && node.field().is_nullable() {
                    return Err(invalid(format!(
                        "Requested field '{}' is not nullable, but Parquet field '{cur_path}' is",
                        req.name()
                    )));
                }
                let mismatch = |what: &str| {
                    invalid(format!(
                        "Requested field '{}' of type {} cannot be read from Parquet {what} '{cur_path}'",
                        req.name(),
                        req.data_type()
                    ))
                };
                match (node.kind(), req.data_type()) {
                    (ParquetFieldKind::Primitive { leaf }, target) => {
                        let column = context.column(*leaf)?;
                        let primitive = column.primitive();
                        let default = default_type(primitive);
                        if !accepts(&default, primitive.physical_type(), target) {
                            return Err(invalid(format!(
                                "Requested field '{}' of type {target} cannot be read from Parquet column \
                                 '{}' of physical type {}, logical type {:?}, converted type {:?}, which reads \
                                 as {default}",
                                req.name(),
                                column.path(),
                                primitive.physical_type(),
                                primitive.logical_type(),
                                primitive.converted_type(),
                            )));
                        }
                        let leaf_lossy = lossy(&default, primitive.physical_type(), target);
                        out.push(
                            ParquetField::new(
                                req.clone(),
                                node.rep_level(),
                                node.def_level(),
                                node.nullable(),
                                node.kind().clone(),
                            )
                            .with_lossy(leaf_lossy),
                        );
                    }
                    (ParquetFieldKind::Struct { .. }, IrType::Struct(fields))
                        if fields.is_empty() =>
                    {
                        return Err(invalid(format!(
                            "Requested struct field '{}' selects no column of Parquet group '{cur_path}': a \
                             struct needs a leaf to read its length and nulls from",
                            req.name()
                        )));
                    }
                    (ParquetFieldKind::Struct { children }, IrType::Struct(fields)) => {
                        let pairs = match_struct_level(children, fields, matching, &cur_path)?;
                        stack.push(Step::Struct(node, req, pairs.len()));
                        for (cn, cr, cp) in pairs.into_iter().rev() {
                            stack.push(Step::Enter(cn, cr, cp));
                        }
                    }
                    (ParquetFieldKind::Struct { .. }, _) => return Err(mismatch("struct")),
                    (
                        ParquetFieldKind::List { element },
                        IrType::List(item)
                        | IrType::LargeList(item)
                        | IrType::ListView(item)
                        | IrType::LargeListView(item),
                    ) => {
                        stack.push(Step::List(node, req));
                        stack.push(Step::Enter(element, item, cur_path));
                    }
                    (ParquetFieldKind::List { element }, IrType::FixedSizeList(item, _)) => {
                        stack.push(Step::List(node, req));
                        stack.push(Step::Enter(element, item, cur_path));
                    }
                    (ParquetFieldKind::List { .. }, _) => return Err(mismatch("list")),
                    (ParquetFieldKind::Map { key, value }, IrType::Map(map)) => {
                        stack.push(Step::Map(node, req));
                        stack.push(Step::Enter(value, &map.value, cur_path.clone()));
                        stack.push(Step::Enter(key, &map.key, cur_path));
                    }
                    (ParquetFieldKind::Map { .. }, _) => return Err(mismatch("map")),
                }
            }
            Step::Struct(node, req, count) => {
                let start = out.len() - count;
                let children = out.split_off(start);
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Struct { children },
                ));
            }
            Step::List(node, req) => {
                let element = Box::new(out.pop().expect("list element processed"));
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::List { element },
                ));
            }
            Step::Map(node, req) => {
                let value = Box::new(out.pop().expect("map value processed"));
                let key = Box::new(out.pop().expect("map key processed"));
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Map { key, value },
                ));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{ConvertedType, LogicalType, PhysicalType, Repetition};

    use crate::schema::read::{HintSchema, ReadSchemaOptions, parquet_to_schema};
    use crate::schema::{IrField, IrMap, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY};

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
}
