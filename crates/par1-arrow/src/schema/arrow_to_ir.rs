//! Converts Arrow schemas to IR types and schema hints.
//!
//! A requested schema needs an IR type for every field. A hint can keep
//! the usable fields even when a sibling has an unsupported type.

use std::collections::BTreeMap;

use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::read::{HintField, HintSchema, HintType};
use par1_ir::schema::{DictKey, IntervalUnit, IrField, IrMap, IrSchema, IrType as I, TimeUnit};

use super::depth::{MAX_TYPE_DEPTH, next_depth};

/// Prefix shared by Parquet virtual column Arrow extension type names.
pub(crate) const VIRTUAL_EXTENSION_PREFIX: &str = "parquet.virtual.";

/// Returns `true` if `field` carries a `parquet.virtual.*` Arrow extension
/// type name.
pub(crate) fn is_virtual_extension_field(field: &ArrowField) -> bool {
    field
        .extension_type_name()
        .is_some_and(|name| name.starts_with(VIRTUAL_EXTENSION_PREFIX))
}

/// Copies `field`'s metadata into a [`BTreeMap`], stripping
/// `ARROW:extension:name` and `ARROW:extension:metadata` only when `field`
/// carries a `parquet.virtual.*` extension type.
///
/// Non-virtual extension metadata (such as `arrow.uuid`) and unrelated keys
/// (such as `PARQUET:field_id`) are preserved unchanged.
fn sanitize_hint_field_metadata(field: &ArrowField) -> BTreeMap<String, String> {
    let strip_virtual = is_virtual_extension_field(field);
    field
        .metadata()
        .iter()
        .filter(|(k, _)| {
            !strip_virtual
                || (k.as_str() != EXTENSION_TYPE_NAME_KEY
                    && k.as_str() != EXTENSION_TYPE_METADATA_KEY)
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Rejects any top-level or nested field in `schema` carrying a
/// `parquet.virtual.*` Arrow extension type name.
///
/// Requested schemas describe physical Parquet columns only; virtual columns
/// must be registered separately via `ScanOptions::with_virtual_column` or
/// `ScanOptions::with_virtual_columns`.
pub(crate) fn reject_virtual_columns_in_schema(schema: &ArrowSchema) -> Result<()> {
    enum Item<'a> {
        Field(&'a ArrowField, usize),
        Type(&'a A, usize),
    }

    let mut stack: Vec<Item<'_>> = schema
        .fields()
        .iter()
        .rev()
        .map(|f| Item::Field(f, MAX_TYPE_DEPTH))
        .collect();

    while let Some(item) = stack.pop() {
        match item {
            Item::Field(field, rem) => {
                if is_virtual_extension_field(field) {
                    let ext_name = field
                        .extension_type_name()
                        .unwrap_or(VIRTUAL_EXTENSION_PREFIX);
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Requested schema contains virtual column field {:?} \
                         (extension type '{}'); requested schemas only match physical \
                         Parquet columns—register virtual columns via \
                         ScanOptions::with_virtual_column or \
                         ScanOptions::with_virtual_columns instead",
                        field.name(),
                        ext_name,
                    )));
                }
                stack.push(Item::Type(field.data_type(), rem));
            }
            Item::Type(data, rem) => {
                let rem = next_depth(rem)?;
                match data {
                    A::List(child)
                    | A::ListView(child)
                    | A::LargeList(child)
                    | A::LargeListView(child)
                    | A::FixedSizeList(child, _)
                    | A::Map(child, _) => {
                        stack.push(Item::Field(child, rem));
                    }
                    A::Struct(children) => {
                        for child in children.iter().rev() {
                            stack.push(Item::Field(child, rem));
                        }
                    }
                    A::Union(children, _) => {
                        let start = stack.len();
                        for (_, child) in children.iter() {
                            stack.push(Item::Field(child, rem));
                        }
                        stack[start..].reverse();
                    }
                    A::Dictionary(key, value) => {
                        stack.push(Item::Type(value, rem));
                        stack.push(Item::Type(key, rem));
                    }
                    A::RunEndEncoded(ends, values) => {
                        stack.push(Item::Field(values, rem));
                        stack.push(Item::Field(ends, rem));
                    }
                    A::Null
                    | A::Boolean
                    | A::Int8
                    | A::Int16
                    | A::Int32
                    | A::Int64
                    | A::UInt8
                    | A::UInt16
                    | A::UInt32
                    | A::UInt64
                    | A::Float16
                    | A::Float32
                    | A::Float64
                    | A::Timestamp(_, _)
                    | A::Date32
                    | A::Date64
                    | A::Time32(_)
                    | A::Time64(_)
                    | A::Duration(_)
                    | A::Interval(_)
                    | A::Binary
                    | A::FixedSizeBinary(_)
                    | A::LargeBinary
                    | A::BinaryView
                    | A::Utf8
                    | A::LargeUtf8
                    | A::Utf8View
                    | A::Decimal32(_, _)
                    | A::Decimal64(_, _)
                    | A::Decimal128(_, _)
                    | A::Decimal256(_, _) => {}
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Strict,
    Write,
}

impl Policy {
    const fn is_write(self) -> bool {
        matches!(self, Self::Write)
    }
}

/// Translates an Arrow schema to IR without touching any column data.
pub fn schema_from_arrow(schema: &ArrowSchema) -> Result<IrSchema> {
    translate_schema(schema, Policy::Strict)
}

/// Translates an Arrow schema to an [`IrSchema`] for writing Parquet files.
///
/// Unlike [`schema_from_arrow`], this enforces writer schema rules: it checks
/// nesting depth limits, unwraps `RunEndEncoded` wrappers while hoisting inner
/// value nullability, dictionary ordering, and extension metadata onto the
/// enclosing [`IrField`], validates that map entries are two-field structs with
/// non-nullable valid map keys, and rejects union fields.
#[cfg(feature = "writer")]
pub fn write_schema_from_arrow(schema: &ArrowSchema) -> Result<IrSchema> {
    write_schema_inner(schema)
}

pub(crate) fn write_schema_inner(schema: &ArrowSchema) -> Result<IrSchema> {
    super::depth::check_depth(schema.fields().iter().map(|f| f.data_type()))?;
    let ir = translate_schema(schema, Policy::Write)?;
    for field in ir.fields() {
        par1_ir::schema::validate_map_key_type(field.data_type())?;
    }
    Ok(ir)
}

/// Translates a single Arrow field to an [`IrField`] for writing Parquet
/// files.
///
/// Checks nesting depth limits, unwraps `RunEndEncoded` wrappers while
/// hoisting inner value nullability, dictionary ordering, and extension
/// metadata onto the returned [`IrField`], validates map entry structure and
/// map key types, and rejects union fields.
#[cfg(feature = "writer")]
pub fn write_field_from_arrow(field: &ArrowField) -> Result<IrField> {
    super::depth::check_depth([field.data_type()])?;
    let ir = translate_field(field, Policy::Write, MAX_TYPE_DEPTH)?;
    par1_ir::schema::validate_map_key_type(ir.data_type())?;
    Ok(ir)
}

/// Translates an Arrow [`DataType`](arrow_schema::DataType) to an
/// [`IrType`](par1_ir::schema::IrType) for writing Parquet files.
///
/// Unlike [`type_from_arrow_checked`], this checks nesting depth limits,
/// unwraps `RunEndEncoded` wrappers to their value type, validates map entry
/// structure and map key types, and rejects union types.
#[cfg(feature = "writer")]
pub fn write_type_from_arrow(data: &A) -> Result<I> {
    super::depth::check_depth([data])?;
    let ir = translate_type(data, Policy::Write, MAX_TYPE_DEPTH)?;
    par1_ir::schema::validate_map_key_type(&ir)?;
    Ok(ir)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VirtualHintPolicy {
    /// Preserve every field in place so positional embedded `ARROW:schema`
    /// matching stays aligned, while stripping `parquet.virtual.*` extension
    /// metadata from any field that carries it.
    StripMetadata,
    /// Skip top-level virtual fields and mark nested virtual fields as
    /// [`HintType::Excluded`]. Keep list and map slots in place with the
    /// virtual extension removed.
    #[cfg(any(feature = "reader", test))]
    ExcludeStructFields,
}

impl VirtualHintPolicy {
    const fn exclude_struct_fields(self) -> bool {
        match self {
            Self::StripMetadata => false,
            #[cfg(any(feature = "reader", test))]
            Self::ExcludeStructFields => true,
        }
    }
}

/// Converts the embedded Arrow schema to hints without moving any fields.
///
/// Matching depends on field positions. A stored column may carry an old
/// `parquet.virtual.*` annotation, so the reader removes that annotation
/// and keeps the field. [`HintType::Unsupported`] preserves the positions
/// of fields whose types have no IR equivalent.
pub fn hint_schema_from_arrow(schema: &ArrowSchema) -> Result<HintSchema> {
    let fields = schema
        .fields()
        .iter()
        .map(|f| translate_hint_field(f, VirtualHintPolicy::StripMetadata))
        .collect::<Result<_>>()?;
    Ok(HintSchema {
        fields,
        metadata: schema.metadata().clone().into_iter().collect(),
    })
}

/// Converts an explicit Arrow hint to preferences for the file's columns.
///
/// - Skip virtual fields at the root so they cannot match a file column.
/// - Inside a struct, use [`HintType::Excluded`] to skip the name but remember
///   the original shape when checking the parent extension.
/// - Keep list elements and map entries, keys, and values in place. Strip
///   their virtual annotations so the container still has all its parts.
#[cfg(any(feature = "reader", test))]
pub(crate) fn physical_hint_schema_from_arrow(schema: &ArrowSchema) -> Result<HintSchema> {
    let fields = schema
        .fields()
        .iter()
        .filter(|f| !is_virtual_extension_field(f))
        .map(|f| translate_hint_field(f, VirtualHintPolicy::ExcludeStructFields))
        .collect::<Result<_>>()?;
    Ok(HintSchema {
        fields,
        metadata: schema.metadata().clone().into_iter().collect(),
    })
}

#[inline(never)]
fn translate_hint_leaf(data: &A) -> HintType {
    match translate_scalar_type(data, Policy::Strict, "") {
        Ok(ir) => HintType::Ir(ir),
        Err(_) => HintType::Unsupported,
    }
}

fn translate_hint_field(root: &ArrowField, policy: VirtualHintPolicy) -> Result<HintField> {
    enum Frame<'a> {
        Enter {
            field: &'a ArrowField,
            rem: usize,
            is_map_entries: bool,
        },
        ExcludedChild,
        Struct(&'a ArrowField, usize),
        Wrap(&'a ArrowField, WrapKind),
        Dict {
            field: Option<&'a ArrowField>,
            key: Option<DictKey>,
        },
        EnterType(&'a A, usize),
    }
    enum WrapKind {
        List,
        LargeList,
        ListView,
        LargeListView,
        FixedSizeList(i32),
        Map(bool),
    }
    let mut stack = vec![Frame::Enter {
        field: root,
        rem: MAX_TYPE_DEPTH,
        is_map_entries: false,
    }];
    let mut fields_out: Vec<HintField> = Vec::new();
    let mut types_out: Vec<HintType> = Vec::new();

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter {
                field,
                rem,
                is_map_entries,
            } => {
                let rem = next_depth(rem)?;
                match field.data_type() {
                    A::Struct(children) => {
                        let exclude = policy.exclude_struct_fields() && !is_map_entries;
                        stack.push(Frame::Struct(field, children.len()));
                        for child in children.iter().rev() {
                            if exclude && is_virtual_extension_field(child) {
                                stack.push(Frame::ExcludedChild);
                            } else {
                                stack.push(Frame::Enter {
                                    field: child,
                                    rem,
                                    is_map_entries: false,
                                });
                            }
                        }
                    }
                    A::List(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::List));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: false,
                        });
                    }
                    A::LargeList(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::LargeList));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: false,
                        });
                    }
                    A::ListView(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::ListView));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: false,
                        });
                    }
                    A::LargeListView(c) => {
                        stack.push(Frame::Wrap(field, WrapKind::LargeListView));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: false,
                        });
                    }
                    A::FixedSizeList(c, n) => {
                        stack.push(Frame::Wrap(field, WrapKind::FixedSizeList(*n)));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: false,
                        });
                    }
                    A::Map(c, sorted) => {
                        stack.push(Frame::Wrap(field, WrapKind::Map(*sorted)));
                        stack.push(Frame::Enter {
                            field: c,
                            rem,
                            is_map_entries: true,
                        });
                    }
                    A::Dictionary(k, v) => {
                        stack.push(Frame::Dict {
                            field: Some(field),
                            key: arrow_dict_key(k),
                        });
                        stack.push(Frame::EnterType(v, rem));
                    }
                    A::Union(..) | A::RunEndEncoded(..) => {
                        fields_out.push(make_hint_field(field, HintType::Unsupported));
                    }
                    other => fields_out.push(make_hint_field(field, translate_hint_leaf(other))),
                }
            }
            Frame::ExcludedChild => {
                fields_out.push(HintField {
                    name: String::new(),
                    data_type: HintType::Excluded,
                    dict_is_ordered: None,
                    metadata: BTreeMap::new(),
                });
            }
            Frame::EnterType(data, rem) => {
                let rem = next_depth(rem)?;
                match data {
                    A::Dictionary(k, v) => {
                        stack.push(Frame::Dict {
                            field: None,
                            key: arrow_dict_key(k),
                        });
                        stack.push(Frame::EnterType(v, rem));
                    }
                    A::Union(..) | A::RunEndEncoded(..) => types_out.push(HintType::Unsupported),
                    other => types_out.push(translate_hint_leaf(other)),
                }
            }
            Frame::Struct(field, count) => {
                let start = fields_out.len() - count;
                let children = fields_out.split_off(start);
                fields_out.push(make_hint_field(field, HintType::Struct(children)));
            }
            Frame::Wrap(field, kind) => {
                let child = Box::new(fields_out.pop().expect("child field built"));
                let dt = match kind {
                    WrapKind::List => HintType::List(child),
                    WrapKind::LargeList => HintType::LargeList(child),
                    WrapKind::ListView => HintType::ListView(child),
                    WrapKind::LargeListView => HintType::LargeListView(child),
                    WrapKind::FixedSizeList(n) => HintType::FixedSizeList(child, n),
                    WrapKind::Map(sorted) => HintType::Map(child, sorted),
                };
                fields_out.push(make_hint_field(field, dt));
            }
            Frame::Dict { field, key } => {
                let value = Box::new(types_out.pop().expect("dict value built"));
                let dt = HintType::Dict { key, value };
                match field {
                    Some(f) => fields_out.push(make_hint_field(f, dt)),
                    None => types_out.push(dt),
                }
            }
        }
    }
    Ok(fields_out.pop().expect("root field built"))
}

fn is_binary_hint_type(mut ty: &HintType) -> bool {
    while let HintType::Dict { value, .. } = ty {
        ty = value;
    }
    matches!(ty, HintType::Ir(I::Binary | I::LargeBinary | I::BinaryView))
}

fn make_hint_field(field: &ArrowField, mut data_type: HintType) -> HintField {
    let mut metadata = sanitize_hint_field_metadata(field);
    let is_geoarrow_wkb = metadata
        .get(super::geoarrow::ARROW_EXTENSION_NAME_KEY)
        .is_some_and(|name| name == super::geoarrow::GEOARROW_WKB_EXTENSION_NAME);
    if is_geoarrow_wkb {
        if is_binary_hint_type(&data_type)
            && let Ok(geo) = super::geoarrow::geospatial_from_geoarrow_metadata(
                metadata
                    .get(super::geoarrow::ARROW_EXTENSION_METADATA_KEY)
                    .map(String::as_str),
            )
        {
            let mut cur = &mut data_type;
            while let HintType::Dict { value, .. } = cur {
                cur = value;
            }
            if let HintType::Ir(ir) = cur {
                let base = std::mem::replace(ir, I::Null);
                *ir = base
                    .with_geospatial(geo)
                    .expect("checked binary hint storage");
            }
        } else {
            // Strip invalid or non-binary `geoarrow.wkb` declarations so Arrow
            // extension metadata and IR geospatial types stay consistent.
            metadata.remove(super::geoarrow::ARROW_EXTENSION_NAME_KEY);
            metadata.remove(super::geoarrow::ARROW_EXTENSION_METADATA_KEY);
        }
    }
    HintField {
        name: field.name().clone(),
        data_type,
        dict_is_ordered: field.dict_is_ordered(),
        metadata,
    }
}

pub(crate) const fn arrow_dict_key(data: &A) -> Option<DictKey> {
    match data {
        A::Int8 => Some(DictKey::I8),
        A::Int16 => Some(DictKey::I16),
        A::Int32 => Some(DictKey::I32),
        A::Int64 => Some(DictKey::I64),
        A::UInt8 => Some(DictKey::U8),
        A::UInt16 => Some(DictKey::U16),
        A::UInt32 => Some(DictKey::U32),
        A::UInt64 => Some(DictKey::U64),
        _ => None,
    }
}

fn translate_schema(schema: &ArrowSchema, policy: Policy) -> Result<IrSchema> {
    let mut fields = Vec::with_capacity(schema.fields().len());
    for f in schema.fields() {
        fields.push(translate_field(f, policy, MAX_TYPE_DEPTH)?);
    }
    Ok(IrSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ))
}

enum Step<'a> {
    EnterField(&'a ArrowField, usize),
    EnterType(&'a A, usize),
    BuildField {
        field: &'a ArrowField,
        nullable: bool,
        dict_is_ordered: bool,
        ext_field: Option<&'a ArrowField>,
    },
    Struct(usize),
    Wrap(WrapIr),
    Dict(DictKey),
}

enum WrapIr {
    List,
    LargeList,
    ListView,
    LargeListView,
    FixedSizeList(u32),
    Map(bool),
}

struct UnwrappedField<'a> {
    data_type: &'a A,
    nullable: bool,
    dict_is_ordered: Option<bool>,
    ext_field: Option<&'a ArrowField>,
    rem: usize,
}

fn unwrap_write_field(
    field: &ArrowField,
    policy: Policy,
    mut rem: usize,
) -> Result<UnwrappedField<'_>> {
    let mut data_type = field.data_type();
    let mut nullable = field.is_nullable();
    let mut dict_is_ordered = field.dict_is_ordered();
    let mut ext_field = field
        .metadata()
        .contains_key(super::geoarrow::ARROW_EXTENSION_NAME_KEY)
        .then_some(field);
    if policy.is_write() {
        while let A::RunEndEncoded(_, values) = data_type {
            rem = next_depth(rem)?;
            nullable |= values.is_nullable();
            if let Some(ordered) = values.dict_is_ordered() {
                dict_is_ordered = Some(ordered);
            }
            if ext_field.is_none()
                && values
                    .metadata()
                    .contains_key(super::geoarrow::ARROW_EXTENSION_NAME_KEY)
            {
                ext_field = Some(values.as_ref());
            }
            data_type = values.data_type();
        }
        let mut scan = data_type;
        let mut scan_rem = rem;
        loop {
            match scan {
                A::Dictionary(_, value) => {
                    scan_rem = next_depth(scan_rem)?;
                    scan = value;
                }
                A::RunEndEncoded(_, values) => {
                    scan_rem = next_depth(scan_rem)?;
                    nullable |= values.is_nullable();
                    if ext_field.is_none()
                        && values
                            .metadata()
                            .contains_key(super::geoarrow::ARROW_EXTENSION_NAME_KEY)
                    {
                        ext_field = Some(values.as_ref());
                    }
                    scan = values.data_type();
                }
                _ => break,
            }
        }
    }
    Ok(UnwrappedField {
        data_type,
        nullable,
        dict_is_ordered,
        ext_field,
        rem,
    })
}

/// Peels `RunEndEncoded` wrappers from `field` using the writer schema policy
/// and returns the unwrapped Arrow data type together with the outermost field
/// carrying `ARROW:extension:name` (including REE-hoisted inner value fields).
#[cfg(feature = "writer")]
pub(crate) fn unwrap_write_field_ext(field: &ArrowField) -> Result<(&A, Option<&ArrowField>)> {
    let unwrapped = unwrap_write_field(field, Policy::Write, MAX_TYPE_DEPTH)?;
    Ok((unwrapped.data_type, unwrapped.ext_field))
}

fn unwrap_write_type(mut data: &A, policy: Policy, mut rem: usize) -> Result<(&A, usize)> {
    if policy.is_write() {
        while let A::RunEndEncoded(_, values) = data {
            rem = next_depth(rem)?;
            data = values.data_type();
        }
    }
    Ok((data, rem))
}

fn enclosing_field_name<'a>(stack: &[Step<'a>]) -> &'a str {
    stack
        .iter()
        .rev()
        .find_map(|step| match step {
            Step::BuildField { field, .. } => Some(field.name().as_str()),
            _ => None,
        })
        .unwrap_or("")
}

fn run_steps(mut stack: Vec<Step<'_>>, policy: Policy) -> Result<(Vec<IrField>, Vec<I>)> {
    let mut fields_out: Vec<IrField> = Vec::new();
    let mut types_out: Vec<I> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::EnterField(field, rem) => {
                let unwrapped = unwrap_write_field(field, policy, rem)?;
                stack.push(Step::BuildField {
                    field,
                    nullable: unwrapped.nullable,
                    dict_is_ordered: unwrapped.dict_is_ordered.unwrap_or(false),
                    ext_field: unwrapped.ext_field,
                });
                stack.push(Step::EnterType(unwrapped.data_type, unwrapped.rem));
            }
            Step::EnterType(data, rem) => {
                let (data, rem) = unwrap_write_type(data, policy, rem)?;
                let rem = next_depth(rem)?;
                match data {
                    A::Struct(children) => {
                        stack.push(Step::Struct(children.len()));
                        for child in children.iter().rev() {
                            stack.push(Step::EnterField(child, rem));
                        }
                    }
                    A::List(c) => {
                        stack.push(Step::Wrap(WrapIr::List));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::LargeList(c) => {
                        stack.push(Step::Wrap(WrapIr::LargeList));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::ListView(c) => {
                        stack.push(Step::Wrap(WrapIr::ListView));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::LargeListView(c) => {
                        stack.push(Step::Wrap(WrapIr::LargeListView));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::FixedSizeList(c, n) => {
                        let Ok(size) = u32::try_from(*n) else {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "fixed-size list length must be non-negative, got {n}"
                            )));
                        };
                        stack.push(Step::Wrap(WrapIr::FixedSizeList(size)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Map(c, sorted) => {
                        if policy.is_write() {
                            let A::Struct(entries) = c.data_type() else {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map should contain a struct field child",
                                ));
                            };
                            if entries.len() != 2 {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map entries must contain two fields",
                                ));
                            }
                        }
                        stack.push(Step::Wrap(WrapIr::Map(*sorted)));
                        stack.push(Step::EnterField(c, rem));
                    }
                    A::Dictionary(k, v) => {
                        let Some(key) = arrow_dict_key(k) else {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "dictionary key type must be an integer, got {k}"
                            )));
                        };
                        let _ = next_depth(rem)?;
                        stack.push(Step::Dict(key));
                        stack.push(Step::EnterType(v, rem));
                    }
                    A::RunEndEncoded(..) => match policy {
                        Policy::Strict => {
                            return Err(ParquetError::nyi(
                                "Arrow run-end encoded types cannot be translated to IR",
                            ));
                        }
                        Policy::Write => unreachable!("run-end wrappers unwrapped above"),
                    },
                    leaf => {
                        let field_name = if matches!(leaf, A::Union(..)) {
                            enclosing_field_name(&stack)
                        } else {
                            ""
                        };
                        types_out.push(translate_scalar_type(leaf, policy, field_name)?);
                    }
                }
            }
            Step::BuildField {
                field,
                nullable,
                dict_is_ordered,
                ext_field,
            } => {
                let mut data_type = types_out.pop().expect("field type built");
                if let I::Dict { ordered, .. } = &mut data_type {
                    *ordered = dict_is_ordered;
                }
                let mut metadata = field.metadata().clone();
                if let Some(src) = ext_field
                    && !std::ptr::eq(src, field)
                {
                    if let Some(ext_name) = src
                        .metadata()
                        .get(super::geoarrow::ARROW_EXTENSION_NAME_KEY)
                    {
                        metadata.insert(
                            super::geoarrow::ARROW_EXTENSION_NAME_KEY.to_owned(),
                            ext_name.clone(),
                        );
                    }
                    match src
                        .metadata()
                        .get(super::geoarrow::ARROW_EXTENSION_METADATA_KEY)
                    {
                        Some(ext_meta) => {
                            metadata.insert(
                                super::geoarrow::ARROW_EXTENSION_METADATA_KEY.to_owned(),
                                ext_meta.clone(),
                            );
                        }
                        None => {
                            metadata.remove(super::geoarrow::ARROW_EXTENSION_METADATA_KEY);
                        }
                    }
                }
                if let Some(src) = ext_field
                    && let Some(geo) = super::geoarrow::geospatial_from_arrow_metadata(
                        field.name(),
                        src.metadata(),
                        &data_type,
                    )?
                {
                    data_type = data_type.with_geospatial(geo)?;
                }
                let ir_field =
                    IrField::new(field.name(), data_type, nullable).with_metadata(metadata);
                fields_out.push(ir_field);
            }
            Step::Struct(count) => {
                let start = fields_out.len() - count;
                types_out.push(I::Struct(fields_out.split_off(start).into_boxed_slice()));
            }
            Step::Wrap(kind) => {
                let child = fields_out.pop().expect("child field built");
                let ty = match kind {
                    WrapIr::List => I::List(Box::new(child)),
                    WrapIr::LargeList => I::LargeList(Box::new(child)),
                    WrapIr::ListView => I::ListView(Box::new(child)),
                    WrapIr::LargeListView => I::LargeListView(Box::new(child)),
                    WrapIr::FixedSizeList(n) => I::FixedSizeList(Box::new(child), n),
                    WrapIr::Map(sorted) => {
                        let entries_name = child.name().to_owned();
                        let entries_meta = child.metadata().clone();
                        match child.data_type() {
                            I::Struct(entries) if entries.len() == 2 => I::Map(Box::new(
                                IrMap::new(
                                    entries_name,
                                    entries[0].clone(),
                                    entries[1].clone(),
                                    sorted,
                                )
                                .with_entries_meta(entries_meta),
                            )),
                            I::Struct(_) => {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map entries must contain two fields",
                                ));
                            }
                            _ => {
                                return Err(ParquetError::invalid_input(
                                    "DataType::Map should contain a struct field child",
                                ));
                            }
                        }
                    }
                };
                types_out.push(ty);
            }
            Step::Dict(key) => {
                let value = Box::new(types_out.pop().expect("dict value type built"));
                types_out.push(I::Dict {
                    key,
                    value,
                    ordered: false,
                });
            }
        }
    }
    Ok((fields_out, types_out))
}

fn translate_field(root: &ArrowField, policy: Policy, max_depth: usize) -> Result<IrField> {
    let (mut fields_out, _) = run_steps(vec![Step::EnterField(root, max_depth)], policy)?;
    Ok(fields_out.pop().expect("root field built"))
}

pub(crate) fn ir_time(unit: arrow_schema::TimeUnit) -> TimeUnit {
    match unit {
        arrow_schema::TimeUnit::Second => TimeUnit::Second,
        arrow_schema::TimeUnit::Millisecond => TimeUnit::Millisecond,
        arrow_schema::TimeUnit::Microsecond => TimeUnit::Microsecond,
        arrow_schema::TimeUnit::Nanosecond => TimeUnit::Nanosecond,
    }
}

/// Translates an Arrow logical type to IR.
pub fn type_from_arrow_checked(data: &A) -> Result<I> {
    translate_type(data, Policy::Strict, MAX_TYPE_DEPTH)
}

fn translate_type(data: &A, policy: Policy, max_depth: usize) -> Result<I> {
    let (_, mut types_out) = run_steps(vec![Step::EnterType(data, max_depth)], policy)?;
    Ok(types_out.pop().expect("root type built"))
}

fn translate_scalar_type(data: &A, policy: Policy, field_name: &str) -> Result<I> {
    Ok(match data {
        A::Null => I::Null,
        A::Boolean => I::Boolean,
        A::Int8 => I::Int8,
        A::Int16 => I::Int16,
        A::Int32 => I::Int32,
        A::Int64 => I::Int64,
        A::UInt8 => I::UInt8,
        A::UInt16 => I::UInt16,
        A::UInt32 => I::UInt32,
        A::UInt64 => I::UInt64,
        A::Float16 => I::Float16,
        A::Float32 => I::Float32,
        A::Float64 => I::Float64,
        A::Date32 => I::Date32,
        A::Date64 => I::Date64,
        A::Binary => I::Binary,
        A::LargeBinary => I::LargeBinary,
        A::BinaryView => I::BinaryView,
        A::Utf8 => I::Utf8,
        A::LargeUtf8 => I::LargeUtf8,
        A::Utf8View => I::Utf8View,
        A::Time32(unit) => I::Time32(ir_time(*unit)),
        A::Time64(unit) => I::Time64(ir_time(*unit)),
        A::Duration(unit) => I::Duration(ir_time(*unit)),
        A::Timestamp(unit, timezone) => I::Timestamp(ir_time(*unit), timezone.clone()),
        A::Interval(unit) => I::Interval(match unit {
            arrow_schema::IntervalUnit::YearMonth => IntervalUnit::YearMonth,
            arrow_schema::IntervalUnit::DayTime => IntervalUnit::DayTime,
            arrow_schema::IntervalUnit::MonthDayNano => IntervalUnit::MonthDayNano,
        }),
        A::Decimal32(precision, scale) => I::Decimal32(*precision, *scale),
        A::Decimal64(precision, scale) => I::Decimal64(*precision, *scale),
        A::Decimal128(precision, scale) => I::Decimal128(*precision, *scale),
        A::Decimal256(precision, scale) => I::Decimal256(*precision, *scale),
        A::FixedSizeBinary(width) => {
            let Ok(width) = u32::try_from(*width) else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "fixed-size binary width must be non-negative, got {width}"
                )));
            };
            I::FixedSizeBinary(width)
        }
        A::Union(..) => match policy {
            Policy::Write => {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Parquet does not support writing the union field '{field_name}' (ARROW-8817)"
                )));
            }
            Policy::Strict => {
                return Err(ParquetError::nyi(
                    "Arrow union types cannot be translated to IR",
                ));
            }
        },
        _ => {
            return Err(ParquetError::nyi(
                "Arrow type cannot be translated to a scalar IR type",
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Fields, Schema, UnionFields, UnionMode};
    use par1_format::errors::ParquetErrorKind;

    use super::*;

    fn virtual_field(name: &str, data_type: DataType, ext_name: &str) -> Field {
        Field::new(name, data_type, false).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), ext_name.to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]))
    }

    fn uuid_field(name: &str) -> Field {
        Field::new(name, DataType::FixedSizeBinary(16), true).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "u1".to_owned()),
        ]))
    }

    fn assert_virtual_rejected(schema: &Schema, expected_field: &str, expected_ext: &str) {
        let err = reject_virtual_columns_in_schema(schema).unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains(expected_field), "missing field name: {msg}");
        assert!(msg.contains(expected_ext), "missing extension name: {msg}");
        assert!(
            msg.contains("ScanOptions::with_virtual_column"),
            "missing guidance: {msg}"
        );
    }

    #[test]
    fn reject_virtual_columns_checks_top_level_and_all_nested_containers() {
        // Top-level known and unknown virtual extensions.
        for (name, dt, ext) in [
            ("_rn", DataType::Int64, "parquet.virtual.row_number"),
            ("_rg", DataType::Int64, "parquet.virtual.row_group_index"),
            ("_file", DataType::Utf8, "parquet.virtual.file_name"),
        ] {
            let schema = Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                virtual_field(name, dt, ext),
            ]);
            assert_virtual_rejected(&schema, name, ext);
        }

        // Nested inside Struct, List variants, FixedSizeList, Map, Union, RunEndEncoded, Dictionary.
        let v_rn = Arc::new(virtual_field(
            "_rn",
            DataType::Int64,
            "parquet.virtual.row_number",
        ));
        let v_rg = Arc::new(virtual_field(
            "_rg",
            DataType::Int64,
            "parquet.virtual.row_group_index",
        ));
        let v_file = Arc::new(virtual_field(
            "_file",
            DataType::Utf8,
            "parquet.virtual.file_name",
        ));

        let nested_cases = vec![
            (
                Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![Arc::clone(&v_rn)])),
                    true,
                ),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new("l", DataType::List(Arc::clone(&v_rn)), true),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new("ll", DataType::LargeList(Arc::clone(&v_rg)), true),
                "_rg",
                "parquet.virtual.row_group_index",
            ),
            (
                Field::new("lv", DataType::ListView(Arc::clone(&v_rn)), true),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new("llv", DataType::LargeListView(Arc::clone(&v_rg)), true),
                "_rg",
                "parquet.virtual.row_group_index",
            ),
            (
                Field::new("fsl", DataType::FixedSizeList(Arc::clone(&v_rn), 4), true),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new(
                    "m_entries",
                    DataType::Map(
                        Arc::new(
                            Field::new(
                                "entries",
                                DataType::Struct(Fields::from(vec![
                                    Field::new("key", DataType::Utf8, false),
                                    Field::new("value", DataType::Int64, true),
                                ])),
                                false,
                            )
                            .with_metadata(HashMap::from([
                                (
                                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                                    "parquet.virtual.row_number".to_owned(),
                                ),
                                (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                            ])),
                        ),
                        false,
                    ),
                    true,
                ),
                "entries",
                "parquet.virtual.row_number",
            ),
            (
                Field::new(
                    "m_key",
                    DataType::Map(
                        Arc::new(Field::new(
                            "entries",
                            DataType::Struct(Fields::from(vec![
                                (*v_rn).clone(),
                                Field::new("value", DataType::Int64, true),
                            ])),
                            false,
                        )),
                        false,
                    ),
                    true,
                ),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new(
                    "m_val",
                    DataType::Map(
                        Arc::new(Field::new(
                            "entries",
                            DataType::Struct(Fields::from(vec![
                                Field::new("key", DataType::Utf8, false),
                                (*v_rg).clone(),
                            ])),
                            false,
                        )),
                        false,
                    ),
                    true,
                ),
                "_rg",
                "parquet.virtual.row_group_index",
            ),
            (
                Field::new(
                    "u",
                    DataType::Union(
                        UnionFields::try_new([0], [Arc::clone(&v_file)]).unwrap(),
                        UnionMode::Dense,
                    ),
                    true,
                ),
                "_file",
                "parquet.virtual.file_name",
            ),
            (
                Field::new(
                    "ree_ends",
                    DataType::RunEndEncoded(
                        Arc::clone(&v_rn),
                        Arc::new(Field::new("values", DataType::Int64, true)),
                    ),
                    true,
                ),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new(
                    "ree",
                    DataType::RunEndEncoded(
                        Arc::new(Field::new("run_ends", DataType::Int32, false)),
                        Arc::clone(&v_rn),
                    ),
                    true,
                ),
                "_rn",
                "parquet.virtual.row_number",
            ),
            (
                Field::new(
                    "dict_struct",
                    DataType::Dictionary(
                        Box::new(DataType::Int32),
                        Box::new(DataType::Struct(Fields::from(vec![Arc::clone(&v_rg)]))),
                    ),
                    true,
                ),
                "_rg",
                "parquet.virtual.row_group_index",
            ),
        ];

        for (field, expected_name, expected_ext) in nested_cases {
            let schema = Schema::new(vec![field]);
            assert_virtual_rejected(&schema, expected_name, expected_ext);
        }

        // Non-virtual extensions pass cleanly.
        let allowed = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            uuid_field("uuid"),
            Field::new("wrong_case", DataType::Int64, false).with_metadata(HashMap::from([(
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "PARQUET.VIRTUAL.row_number".to_owned(),
            )])),
        ]);
        reject_virtual_columns_in_schema(&allowed).unwrap();

        // Excessive depth is rejected without overflowing the stack.
        let mut deep = Field::new("leaf", DataType::Int64, true);
        for _ in 0..MAX_TYPE_DEPTH {
            deep = Field::new("wrap", DataType::List(Arc::new(deep)), true);
        }
        let err = reject_virtual_columns_in_schema(&Schema::new(vec![deep])).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }

    #[test]
    fn hint_schema_strips_virtual_metadata_preserving_positions_and_other_metadata() {
        let mut pos = virtual_field("_pos", DataType::Int64, "parquet.virtual.row_number");
        let mut pos_meta = pos.metadata().clone();
        pos_meta.insert("PARQUET:field_id".to_owned(), "3".to_owned());
        pos_meta.insert("custom.key".to_owned(), "kept".to_owned());
        pos = pos.with_metadata(pos_meta);

        let mut nested_rg =
            virtual_field("_rg", DataType::Int64, "parquet.virtual.row_group_index");
        let mut rg_meta = nested_rg.metadata().clone();
        rg_meta.insert("nested.key".to_owned(), "yes".to_owned());
        nested_rg = nested_rg.with_metadata(rg_meta);

        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
            pos,
            uuid_field("uuid"),
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("tag", DataType::LargeUtf8, true),
                    nested_rg,
                ])),
                true,
            ),
        ]);

        let hint = hint_schema_from_arrow(&schema).unwrap();
        // Positions are preserved verbatim for embedded ARROW:schema matching.
        assert_eq!(hint.fields.len(), 5);
        assert_eq!(hint.fields[2].name, "_pos");
        assert!(
            !hint.fields[2]
                .metadata
                .contains_key(EXTENSION_TYPE_NAME_KEY)
        );
        assert!(
            !hint.fields[2]
                .metadata
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
        assert_eq!(
            hint.fields[2]
                .metadata
                .get("PARQUET:field_id")
                .map(String::as_str),
            Some("3")
        );
        assert_eq!(
            hint.fields[2]
                .metadata
                .get("custom.key")
                .map(String::as_str),
            Some("kept")
        );

        // Non-virtual extension metadata is untouched.
        assert_eq!(
            hint.fields[3]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("arrow.uuid")
        );
        assert_eq!(
            hint.fields[3]
                .metadata
                .get(EXTENSION_TYPE_METADATA_KEY)
                .map(String::as_str),
            Some("u1")
        );

        // Nested struct child keeps its slot with virtual metadata stripped.
        let HintType::Struct(meta_children) = &hint.fields[4].data_type else {
            panic!("expected struct hint");
        };
        assert_eq!(meta_children.len(), 2);
        assert_eq!(meta_children[1].name, "_rg");
        assert!(
            !meta_children[1]
                .metadata
                .contains_key(EXTENSION_TYPE_NAME_KEY)
        );
        assert!(
            !meta_children[1]
                .metadata
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
        assert_eq!(
            meta_children[1]
                .metadata
                .get("nested.key")
                .map(String::as_str),
            Some("yes")
        );
    }

    #[test]
    fn physical_hint_schema_excludes_struct_virtuals_and_strips_container_slots() {
        let mut list_elem = virtual_field("item", DataType::Int64, "parquet.virtual.row_number");
        let mut elem_meta = list_elem.metadata().clone();
        elem_meta.insert("PARQUET:field_id".to_owned(), "51".to_owned());
        list_elem = list_elem.with_metadata(elem_meta);

        let map_value = Field::new(
            "value",
            DataType::Struct(Fields::from(vec![
                Field::new("k", DataType::Utf8View, true),
                virtual_field("_v", DataType::Int64, "parquet.virtual.row_number"),
            ])),
            true,
        )
        .with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "parquet.virtual.row_group_index".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
            ("map.val".to_owned(), "keep".to_owned()),
        ]));

        let schema = Schema::new(vec![
            virtual_field("_leading", DataType::Int64, "parquet.virtual.row_number"),
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
            virtual_field("_file", DataType::Utf8, "parquet.virtual.file_name"),
            uuid_field("uuid"),
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("tag", DataType::LargeUtf8, true),
                    virtual_field("_rg", DataType::Int64, "parquet.virtual.row_group_index"),
                ])),
                true,
            ),
            Field::new("items", DataType::LargeList(Arc::new(list_elem)), true),
            Field::new(
                "attrs",
                DataType::Map(
                    Arc::new(Field::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            Field::new("key", DataType::Utf8View, false),
                            map_value,
                        ])),
                        false,
                    )),
                    true,
                ),
                true,
            ),
        ]);

        let hint = physical_hint_schema_from_arrow(&schema).unwrap();
        let names: Vec<&str> = hint.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["id", "name", "uuid", "meta", "items", "attrs"]);

        // Non-virtual extension survives untouched.
        assert_eq!(
            hint.fields[2]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("arrow.uuid")
        );

        // Nested struct virtual child becomes `HintType::Excluded` (empty name/metadata)
        // so physical matching ignores it while par1-ir still sees the wider declared shape.
        let HintType::Struct(meta_children) = &hint.fields[3].data_type else {
            panic!("expected struct hint");
        };
        assert_eq!(meta_children.len(), 2);
        assert_eq!(meta_children[0].name, "tag");
        assert_eq!(meta_children[1].data_type, HintType::Excluded);
        assert!(meta_children[1].metadata.is_empty());

        // List element is retained with virtual metadata stripped and field_id preserved.
        let HintType::LargeList(elem) = &hint.fields[4].data_type else {
            panic!("expected large list hint");
        };
        assert!(!elem.metadata.contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(!elem.metadata.contains_key(EXTENSION_TYPE_METADATA_KEY));
        assert_eq!(
            elem.metadata.get("PARQUET:field_id").map(String::as_str),
            Some("51")
        );

        // Map keeps its 2-field entry struct while stripping virtual metadata on value
        // and marking virtual children inside value's nested struct as `HintType::Excluded`.
        let HintType::Map(entries, true) = &hint.fields[5].data_type else {
            panic!("expected sorted map hint");
        };
        let HintType::Struct(kv) = &entries.data_type else {
            panic!("expected map entries struct");
        };
        assert_eq!(kv.len(), 2);
        assert_eq!(kv[0].name, "key");
        assert_eq!(kv[1].name, "value");
        assert!(!kv[1].metadata.contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(!kv[1].metadata.contains_key(EXTENSION_TYPE_METADATA_KEY));
        assert_eq!(
            kv[1].metadata.get("map.val").map(String::as_str),
            Some("keep")
        );
        let HintType::Struct(val_children) = &kv[1].data_type else {
            panic!("expected nested struct inside map value");
        };
        assert_eq!(val_children.len(), 2);
        assert_eq!(val_children[0].name, "k");
        assert_eq!(val_children[1].data_type, HintType::Excluded);
        assert!(val_children[1].metadata.is_empty());
    }

    #[test]
    fn physical_hint_marks_nested_virtual_children_excluded_and_preserves_container_declarations() {
        let struct_with_virt = ArrowField::new(
            "with_virt",
            A::Struct(
                vec![
                    Arc::new(ArrowField::new("x", A::Int32, false)),
                    Arc::new(virtual_field(
                        "_pos",
                        A::Int64,
                        "parquet.virtual.row_number",
                    )),
                ]
                .into(),
            ),
            true,
        )
        .with_metadata(std::collections::HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.struct".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "p".to_owned()),
            ("user.keep".to_owned(), "yes".to_owned()),
        ]));
        let list_wrapping = ArrowField::new(
            "list_wrapped",
            A::List(Arc::new(struct_with_virt.clone())),
            true,
        )
        .with_metadata(std::collections::HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "ext.list".to_owned()),
            ("list.keep".to_owned(), "yes".to_owned()),
        ]));
        let map_entries = ArrowField::new(
            "entries",
            A::Struct(
                vec![
                    Arc::new(ArrowField::new("key", A::Utf8, false)),
                    Arc::new(
                        ArrowField::new("value", struct_with_virt.data_type().clone(), true)
                            .with_metadata(std::collections::HashMap::from([(
                                EXTENSION_TYPE_NAME_KEY.to_owned(),
                                "ext.val".to_owned(),
                            )])),
                    ),
                ]
                .into(),
            ),
            false,
        )
        .with_metadata(std::collections::HashMap::from([(
            EXTENSION_TYPE_NAME_KEY.to_owned(),
            "ext.entries".to_owned(),
        )]));
        let map_wrapping =
            ArrowField::new("map_wrapped", A::Map(Arc::new(map_entries), false), true)
                .with_metadata(std::collections::HashMap::from([(
                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                    "ext.map".to_owned(),
                )]));

        let schema = ArrowSchema::new(vec![struct_with_virt, list_wrapping, map_wrapping]);
        let hint = physical_hint_schema_from_arrow(&schema).unwrap();

        // Container non-virtual extension declarations stay intact so par1-ir can
        // invalidate them via `HintType::Excluded` without resurrecting embedded extensions.
        assert_eq!(
            hint.fields[0]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("ext.struct")
        );
        let HintType::Struct(kids) = &hint.fields[0].data_type else {
            panic!("expected struct");
        };
        assert_eq!(kids[1].data_type, HintType::Excluded);
        assert_eq!(
            hint.fields[1]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("ext.list")
        );
        assert_eq!(
            hint.fields[2]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("ext.map")
        );
        let HintType::Map(ent, false) = &hint.fields[2].data_type else {
            panic!("expected map");
        };
        assert_eq!(
            ent.metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("ext.entries")
        );
        let HintType::Struct(kv) = &ent.data_type else {
            panic!("expected map entries struct");
        };
        assert_eq!(
            kv[1]
                .metadata
                .get(EXTENSION_TYPE_NAME_KEY)
                .map(String::as_str),
            Some("ext.val")
        );
        let HintType::Struct(val_kids) = &kv[1].data_type else {
            panic!("expected map value struct");
        };
        assert_eq!(val_kids[1].data_type, HintType::Excluded);
    }
}
