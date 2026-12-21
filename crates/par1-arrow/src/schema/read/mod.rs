//! Conversion of a Parquet schema into an Arrow schema and nested assembly
//! plan ([`ArrowSchemaMapping`]), delegated to [`par1_ir::schema::read`].
//!
//! - Use [`parquet_to_arrow`] to derive an Arrow schema from a Parquet
//!   [`SchemaDescriptor`] and optional footer key-value metadata, optionally
//!   incorporating an embedded `ARROW:schema` IPC hint when the `ipc` feature
//!   is enabled.
//! - Use [`parquet_to_arrow_requested`] to map a Parquet schema onto a
//!   caller-supplied Arrow schema matched by [`FieldMatching`] (`Name`,
//!   `FieldId`, or `Position`).
//! - Use [`decode_arrow_schema`] to decode an `ARROW:schema` metadata value
//!   directly (requires the `ipc` feature).

mod embedded;

use std::sync::Arc;

use arrow_schema::{DataType, FieldRef, Metadata, Schema, SchemaRef, TimeUnit};
use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;
use par1_ir::schema::read as ir_read;
use par1_ir::schema::{self as ir, LeafLookup};

pub use embedded::decode_arrow_schema;
pub use par1_ir::schema::{FieldMatching, LossyTarget, MAX_NESTING_DEPTH};

use super::arrow_to_ir::{
    hint_schema_from_arrow, ir_time, reject_virtual_columns_in_schema, schema_from_arrow,
};
use super::ir_to_arrow::field_to_arrow;
use super::write::ARROW_SCHEMA_META_KEY;

/// How [`parquet_to_arrow`] chooses Arrow types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowSchemaOptions {
    /// Follow the Arrow schema embedded under `ARROW:schema`, where it fits
    /// the Parquet schema (default: `true`). Decoding needs the `ipc` feature;
    /// without it, the embedded schema is ignored.
    pub use_embedded_arrow_schema: bool,
    /// Read strings and binaries as `Utf8View` and `BinaryView`, after the
    /// embedded schema (default: `false`). Dictionaries are kept.
    pub force_view_types: bool,
    /// Read a `BYTE_ARRAY` without a logical or converted type as a string
    /// of the layout its binary type has (`Utf8` for `Binary`, ...), in a
    /// dictionary too (default: `false`).
    pub binary_as_string: bool,
    /// The type of every `INT96` leaf. `None` (the default) uses
    /// `Timestamp(Nanosecond, None)`, or the timestamp requested by the
    /// embedded schema.
    pub int96: Option<Int96Timestamp>,
}

impl Default for ArrowSchemaOptions {
    fn default() -> Self {
        Self {
            use_embedded_arrow_schema: true,
            force_view_types: false,
            binary_as_string: false,
            int96: None,
        }
    }
}

/// The Arrow timestamp `INT96` values are read as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Int96Timestamp {
    /// The timestamp unit.
    pub unit: TimeUnit,
    /// The timezone of the Arrow type; values are not shifted.
    pub timezone: Option<Arc<str>>,
}

/// One Arrow field and how a decoder assembles it from Parquet leaf columns.
pub type ParquetField = ir::ParquetField<FieldRef>;

/// The shape of a [`ParquetField`].
pub type ParquetFieldKind = ir::ParquetFieldKind<FieldRef>;

fn arrow_field_from_ir(root: &ir::ParquetField) -> Result<ParquetField> {
    fn wrap_field(base: &ir::IrField, data_type: DataType) -> FieldRef {
        let field = arrow_schema::Field::new(base.name(), data_type, base.is_nullable())
            .with_metadata(
                base.metadata()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<Metadata>(),
            );
        Arc::new(field)
    }
    enum Step<'a> {
        Enter(&'a ir::ParquetField),
        Struct(&'a ir::ParquetField, usize),
        List(&'a ir::ParquetField),
        Map(&'a ir::ParquetField),
    }
    let mut stack = vec![Step::Enter(root)];
    let mut out: Vec<ParquetField> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node) => match node.kind() {
                ir::ParquetFieldKind::Primitive { leaf } => out.push(
                    ParquetField::new(
                        field_to_arrow(node.field())?,
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Primitive { leaf: *leaf },
                    )
                    .with_lossy(node.lossy()),
                ),
                ir::ParquetFieldKind::Struct { children } => {
                    stack.push(Step::Struct(node, children.len()));
                    for child in children.iter().rev() {
                        stack.push(Step::Enter(child));
                    }
                }
                ir::ParquetFieldKind::List { element } => {
                    stack.push(Step::List(node));
                    stack.push(Step::Enter(element));
                }
                ir::ParquetFieldKind::Map { key, value } => {
                    stack.push(Step::Map(node));
                    stack.push(Step::Enter(value));
                    stack.push(Step::Enter(key));
                }
            },
            Step::Struct(node, count) => {
                let start = out.len() - count;
                let children = out.split_off(start);
                let fields = children.iter().map(|c| Arc::clone(c.field())).collect();
                out.push(
                    ParquetField::new(
                        wrap_field(node.field(), DataType::Struct(fields)),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Struct { children },
                    )
                    .with_lossy(node.lossy()),
                );
            }
            Step::List(node) => {
                let element = out.pop().expect("list element built");
                let item = Arc::clone(element.field());
                let dt = match node.field().data_type() {
                    ir::IrType::LargeList(_) => DataType::LargeList(item),
                    ir::IrType::ListView(_) => DataType::ListView(item),
                    ir::IrType::LargeListView(_) => DataType::LargeListView(item),
                    ir::IrType::FixedSizeList(_, n) => DataType::FixedSizeList(
                        item,
                        i32::try_from(*n).map_err(|_| {
                            ParquetError::invalid_input("fixed-size list length exceeds i32::MAX")
                        })?,
                    ),
                    _ => DataType::List(item),
                };
                out.push(
                    ParquetField::new(
                        wrap_field(node.field(), dt),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::List {
                            element: Box::new(element),
                        },
                    )
                    .with_lossy(node.lossy()),
                );
            }
            Step::Map(node) => {
                let value = out.pop().expect("map value built");
                let key = out.pop().expect("map key built");
                let ir::IrType::Map(map) = node.field().data_type() else {
                    return Err(ParquetError::general("expected Map IR field"));
                };
                let entries_base = map.entries_field();
                let entries = wrap_field(
                    &entries_base,
                    DataType::Struct(
                        vec![Arc::clone(key.field()), Arc::clone(value.field())].into(),
                    ),
                );
                out.push(
                    ParquetField::new(
                        wrap_field(node.field(), DataType::Map(entries, map.sorted)),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Map {
                            key: Box::new(key),
                            value: Box::new(value),
                        },
                    )
                    .with_lossy(node.lossy()),
                );
            }
        }
    }
    Ok(out.pop().expect("root field built"))
}

fn record_leaves(node: &ParquetField, root: usize, info: &mut [Option<(FieldRef, usize)>]) {
    match node.kind() {
        ParquetFieldKind::Primitive { leaf } => {
            if let Some(slot) = info.get_mut(*leaf) {
                *slot = Some((Arc::clone(node.field()), root));
            }
        }
        ParquetFieldKind::Struct { children } => {
            for child in children {
                record_leaves(child, root, info);
            }
        }
        ParquetFieldKind::List { element } => record_leaves(element, root, info),
        ParquetFieldKind::Map { key, value } => {
            record_leaves(key, root, info);
            record_leaves(value, root, info);
        }
    }
}

/// The Arrow schema of a Parquet schema, assembly trees for each top-level
/// field, and lookups between Arrow fields and leaf columns.
#[derive(Debug, Clone)]
pub struct ArrowSchemaMapping {
    inner: ir_read::SchemaMapping,
    schema: SchemaRef,
    fields: Vec<ParquetField>,
    leaf_info: Vec<Option<(FieldRef, usize)>>,
}

impl ArrowSchemaMapping {
    fn from_ir(inner: ir_read::SchemaMapping) -> Result<Self> {
        let fields = inner
            .fields()
            .iter()
            .map(arrow_field_from_ir)
            .collect::<Result<Vec<_>>>()?;
        let metadata: Metadata = inner
            .schema()
            .metadata()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            fields
                .iter()
                .map(|f| Arc::clone(f.field()))
                .collect::<Vec<_>>(),
            metadata,
        ));
        debug_assert!(
            reject_virtual_columns_in_schema(&schema).is_ok(),
            "physical ArrowSchemaMapping schema must not contain parquet.virtual.* extension fields"
        );
        let mut leaf_info = vec![None; inner.num_parquet_leaves()];
        for (root, field) in fields.iter().enumerate() {
            record_leaves(field, root, &mut leaf_info);
        }
        Ok(Self {
            inner,
            schema,
            fields,
            leaf_info,
        })
    }

    fn lookup(&self) -> &Arc<LeafLookup> {
        self.inner.lookup()
    }

    /// The Arrow schema.
    #[inline]
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// One tree per field of [`Self::schema`].
    #[inline]
    pub fn fields(&self) -> &[ParquetField] {
        &self.fields
    }

    /// The leaf columns this mapping reads, in schema order.
    pub fn leaves(&self) -> Vec<usize> {
        self.inner.leaves()
    }

    /// The number of leaf columns of the Parquet schema (read or not).
    #[inline]
    pub fn num_parquet_leaves(&self) -> usize {
        self.inner.num_parquet_leaves()
    }

    /// The leaf of the top-level primitive column `name`.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        self.lookup().leaf_for_path(&[name])
    }

    /// The leaf at the Parquet path `parts`, one name per level.
    pub fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        self.lookup().leaf_for_path(parts)
    }

    /// The leaves under the Parquet path `parts`, in schema order.
    pub fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        self.lookup().leaves_for_path(parts)
    }

    /// The leaf whose Parquet field id is `id`.
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.lookup().leaf_for_field_id(id)
    }

    /// The leaves under the Parquet fields carrying field id `id`, in schema order.
    pub fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        self.lookup().leaves_for_field_id(id)
    }

    /// The Arrow field leaf `leaf` is read as, or `None` when unread.
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.leaf_info.get(leaf)?.as_ref().map(|(field, _)| field)
    }

    /// The top-level field index owning `leaf`, or `None` when unread.
    pub fn root_for_leaf(&self, leaf: usize) -> Option<usize> {
        self.leaf_info.get(leaf)?.as_ref().map(|(_, root)| *root)
    }

    /// Projects this mapping onto `leaves`, retaining enclosing groups and map keys.
    pub fn project_leaves(&self, leaves: &[usize]) -> Result<Self> {
        Self::from_ir(self.inner.project_leaves(leaves)?)
    }

    /// Projects this mapping onto the top-level field indices `roots`.
    pub fn project_roots(&self, roots: &[usize]) -> Result<Self> {
        Self::from_ir(self.inner.project_roots(roots)?)
    }
}

pub(crate) fn embedded_hint_schema(key_values: &[KeyValue]) -> Option<ir_read::HintSchema> {
    if !cfg!(feature = "ipc") {
        return None;
    }
    let value = key_values
        .iter()
        .rfind(|kv| kv.key() == ARROW_SCHEMA_META_KEY && kv.value().is_some())
        .and_then(KeyValue::value)?;
    let embedded = decode_arrow_schema(value).ok()?;
    hint_schema_from_arrow(&embedded).ok()
}

/// Derives an Arrow schema and [`ArrowSchemaMapping`] from Parquet `schema`
/// and optional footer `key_value_metadata` under `options`.
///
/// When [`ArrowSchemaOptions::use_embedded_arrow_schema`] is `true` and the
/// `ipc` feature is enabled, the last `ARROW:schema` entry in
/// `key_value_metadata` is decoded and applied as a type/metadata hint
/// wherever it is compatible with `schema`; incompatible or malformed hints
/// are ignored, and any `parquet.virtual.*` extension metadata carried by
/// embedded fields is stripped so physical columns are never tagged as
/// virtual. The returned [`ArrowSchemaMapping`] provides the resolved Arrow
/// schema, per-field [`ParquetField`] assembly trees, and leaf lookup methods.
pub fn parquet_to_arrow(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &ArrowSchemaOptions,
) -> Result<ArrowSchemaMapping> {
    let hint = options
        .use_embedded_arrow_schema
        .then(|| embedded_hint_schema(key_value_metadata.unwrap_or_default()))
        .flatten();
    let ir_options = ir_read::ReadSchemaOptions {
        force_view_types: options.force_view_types,
        binary_as_string: options.binary_as_string,
        int96: options.int96.as_ref().map(|ts| ir_read::Int96Timestamp {
            unit: ir_time(ts.unit),
            timezone: ts.timezone.clone(),
        }),
    };
    let mapping =
        ir_read::parquet_to_schema(schema, key_value_metadata, &ir_options, hint.as_ref())?;
    ArrowSchemaMapping::from_ir(mapping)
}

/// Maps Parquet `schema` onto a caller-supplied `requested` Arrow schema,
/// matching columns according to `matching` ([`FieldMatching::Name`],
/// [`FieldMatching::FieldId`], or [`FieldMatching::Position`]).
///
/// Supports projecting a subset of fields, renaming fields (when matching by
/// `FieldId` or `Position`), and requesting compatible Arrow representations
/// (such as `Utf8View` for Parquet UTF-8 columns). Returns
/// [`ParquetErrorKind::InvalidInput`] if `requested` contains any top-level or
/// nested `parquet.virtual.*` virtual column field, or if a requested field
/// cannot be matched or has an Arrow type incompatible with the underlying
/// Parquet column.
pub fn parquet_to_arrow_requested(
    schema: &SchemaDescriptor,
    requested: &Schema,
    matching: FieldMatching,
) -> Result<ArrowSchemaMapping> {
    reject_virtual_columns_in_schema(requested)?;
    let ir_requested = schema_from_arrow(requested).map_err(|err| {
        if matches!(err.kind(), ParquetErrorKind::NYI(_)) {
            ParquetError::invalid_input(err.to_string())
        } else {
            err
        }
    })?;
    let mapping = ir_read::parquet_to_requested(schema, &ir_requested, matching)?;
    ArrowSchemaMapping::from_ir(mapping)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use arrow_schema::{DataType, Field, Fields, Schema};
    use par1_format::errors::ParquetErrorKind;

    use super::*;
    use crate::schema::{PARQUET_FIELD_ID_META_KEY, arrow_to_parquet_schema};

    fn with_field_id(mut field: Field, id: &str) -> Field {
        let mut meta = field.metadata().clone();
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_owned());
        field = field.with_metadata(meta);
        field
    }

    fn virtual_field(name: &str, data_type: DataType, ext_name: &str) -> Field {
        Field::new(name, data_type, false).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), ext_name.to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]))
    }

    fn uuid_field(name: &str) -> Field {
        Field::new(name, DataType::FixedSizeBinary(16), true).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "v1".to_owned()),
        ]))
    }

    #[test]
    fn parquet_to_arrow_requested_rejects_virtual_columns_across_matching_modes() {
        let physical = Schema::new(vec![
            with_field_id(Field::new("id", DataType::Int64, false), "1"),
            with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
            with_field_id(
                Field::new(
                    "meta",
                    DataType::Struct(Fields::from(vec![
                        with_field_id(Field::new("tag", DataType::Utf8, true), "4"),
                        with_field_id(Field::new("_nested", DataType::Int64, false), "5"),
                    ])),
                    true,
                ),
                "3",
            ),
            with_field_id(Field::new("uuid", DataType::FixedSizeBinary(16), true), "6"),
        ]);
        let pq_schema = arrow_to_parquet_schema(&physical, false, None).unwrap();

        for matching in [
            FieldMatching::Name,
            FieldMatching::FieldId,
            FieldMatching::Position,
        ] {
            // Top-level virtual column matching physical name, field_id, and position is still rejected.
            let top_rn = Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(
                    virtual_field("_pos", DataType::Int64, "parquet.virtual.row_number"),
                    "2",
                ),
            ]);
            let err = parquet_to_arrow_requested(&pq_schema, &top_rn, matching).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains("_pos"), "{msg}");
            assert!(msg.contains("parquet.virtual.row_number"), "{msg}");
            assert!(msg.contains("ScanOptions::with_virtual_column"), "{msg}");

            // Unknown parquet.virtual.* extension is also rejected.
            let unknown = Schema::new(vec![with_field_id(
                virtual_field("_file", DataType::Utf8, "parquet.virtual.file_name"),
                "1",
            )]);
            let err = parquet_to_arrow_requested(&pq_schema, &unknown, matching).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            assert!(err.to_string().contains("parquet.virtual.file_name"));

            // Nested struct child with parquet.virtual.* is rejected.
            let nested = Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
                with_field_id(
                    Field::new(
                        "meta",
                        DataType::Struct(Fields::from(vec![
                            with_field_id(Field::new("tag", DataType::Utf8, true), "4"),
                            with_field_id(
                                virtual_field(
                                    "_nested",
                                    DataType::Int64,
                                    "parquet.virtual.row_group_index",
                                ),
                                "5",
                            ),
                        ])),
                        true,
                    ),
                    "3",
                ),
            ]);
            let err = parquet_to_arrow_requested(&pq_schema, &nested, matching).unwrap_err();
            assert!(
                matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
                "expected InvalidInput for {matching:?}, got {err:?}"
            );
            let msg = err.to_string();
            assert!(msg.contains("_nested"), "{msg}");
            assert!(msg.contains("parquet.virtual.row_group_index"), "{msg}");

            // Non-virtual Arrow extensions pass through cleanly.
            let with_uuid = Schema::new(vec![
                with_field_id(Field::new("id", DataType::Int64, false), "1"),
                with_field_id(Field::new("_pos", DataType::Int64, false), "2"),
                with_field_id(
                    Field::new(
                        "meta",
                        DataType::Struct(Fields::from(vec![with_field_id(
                            Field::new("tag", DataType::Utf8, true),
                            "4",
                        )])),
                        true,
                    ),
                    "3",
                ),
                with_field_id(uuid_field("uuid"), "6"),
            ]);
            let mapped = parquet_to_arrow_requested(&pq_schema, &with_uuid, matching).unwrap();
            let uuid_out = mapped.schema().field(3);
            assert_eq!(uuid_out.extension_type_name(), Some("arrow.uuid"));
            assert_eq!(uuid_out.extension_type_metadata(), Some("v1"));
        }
    }

    #[cfg(feature = "ipc")]
    #[test]
    fn parquet_to_arrow_embedded_schema_strips_virtual_extensions_and_keeps_sibling_hints() {
        use crate::schema::arrow_to_ir::is_virtual_extension_field;
        use crate::schema::embed_arrow_schema;

        let pos_field = Field::new("_pos", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "parquet.virtual.row_number".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
            ("custom.pos".to_owned(), "keep".to_owned()),
        ]));

        let embedded = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
            pos_field,
            uuid_field("uuid"),
            Field::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    Field::new("tag", DataType::LargeUtf8, true),
                    virtual_field("_rg", DataType::Int64, "parquet.virtual.row_group_index"),
                ])),
                true,
            ),
        ]);
        let pq_schema = arrow_to_parquet_schema(&embedded, false, None).unwrap();
        let mut kv = None;
        embed_arrow_schema(&embedded, &mut kv);

        let mapped =
            parquet_to_arrow(&pq_schema, kv.as_deref(), &ArrowSchemaOptions::default()).unwrap();
        let out = mapped.schema();

        // Sibling embedded hints still apply.
        assert_eq!(out.field(1).data_type(), &DataType::Utf8View);

        // Top-level physical _pos has virtual extension metadata stripped while keeping other metadata.
        let pos_out = out.field(2);
        assert_eq!(pos_out.name(), "_pos");
        assert!(!is_virtual_extension_field(pos_out));
        assert!(!pos_out.metadata().contains_key(EXTENSION_TYPE_NAME_KEY));
        assert!(!pos_out.metadata().contains_key(EXTENSION_TYPE_METADATA_KEY));
        assert_eq!(
            pos_out.metadata().get("custom.pos").map(String::as_str),
            Some("keep")
        );

        // Non-virtual extension passes through untouched.
        let uuid_out = out.field(3);
        assert_eq!(uuid_out.extension_type_name(), Some("arrow.uuid"));
        assert_eq!(uuid_out.extension_type_metadata(), Some("v1"));

        // Nested struct retains LargeUtf8 sibling hint and strips virtual extension metadata.
        let DataType::Struct(meta_children) = out.field(4).data_type() else {
            panic!("expected struct");
        };
        assert_eq!(meta_children[0].data_type(), &DataType::LargeUtf8);
        assert!(!is_virtual_extension_field(&meta_children[1]));
        assert!(
            !meta_children[1]
                .metadata()
                .contains_key(EXTENSION_TYPE_NAME_KEY)
        );
        assert!(
            !meta_children[1]
                .metadata()
                .contains_key(EXTENSION_TYPE_METADATA_KEY)
        );
    }
}
