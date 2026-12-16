//! Conversion of a Parquet schema to an Arrow schema (the read direction),
//! delegated to [`par1_ir::schema::read`].

mod embedded;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_schema::{DataType, FieldRef, Metadata, Schema, SchemaRef, TimeUnit};
use par1_format::errors::{ParquetError, ParquetErrorKind, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;
use par1_ir::schema::read as ir_read;
use par1_ir::schema::{self as ir, LeafLookup};

pub use embedded::decode_arrow_schema;
pub use par1_ir::schema::{FieldMatching, LossyTarget, MAX_NESTING_DEPTH};

use crate::arrow_to_ir::{hint_schema_from_arrow, ir_time, schema_from_arrow};
use crate::schema::ARROW_SCHEMA_META_KEY;
use crate::schema::native_schema::field_to_arrow;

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
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetField {
    field: FieldRef,
    rep_level: i16,
    def_level: i16,
    nullable: bool,
    kind: ParquetFieldKind,
    lossy: Option<LossyTarget>,
}

/// The shape of a [`ParquetField`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParquetFieldKind {
    /// A leaf column, decoded to the type of the field.
    Primitive {
        /// The index of the leaf column in the Parquet schema.
        leaf: usize,
    },
    /// A struct of the fields, in the order of the Arrow struct.
    Struct {
        /// The fields.
        children: Vec<ParquetField>,
    },
    /// A list (of any Arrow list type) of the element.
    List {
        /// The element.
        element: Box<ParquetField>,
    },
    /// A map of the key and the value.
    Map {
        /// The key.
        key: Box<ParquetField>,
        /// The value.
        value: Box<ParquetField>,
    },
}

impl ParquetField {
    fn from_ir(root: &ir::ParquetField) -> Result<Self> {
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
        let mut out: Vec<Self> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(node) => match node.kind() {
                    ir::ParquetFieldKind::Primitive { leaf } => out.push(Self {
                        field: field_to_arrow(node.field())?,
                        rep_level: node.rep_level(),
                        def_level: node.def_level(),
                        nullable: node.nullable(),
                        kind: ParquetFieldKind::Primitive { leaf: *leaf },
                        lossy: node.lossy(),
                    }),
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
                    let fields = children.iter().map(|c| Arc::clone(&c.field)).collect();
                    out.push(Self {
                        field: wrap_field(node.field(), DataType::Struct(fields)),
                        rep_level: node.rep_level(),
                        def_level: node.def_level(),
                        nullable: node.nullable(),
                        kind: ParquetFieldKind::Struct { children },
                        lossy: node.lossy(),
                    });
                }
                Step::List(node) => {
                    let element = out.pop().expect("list element built");
                    let item = Arc::clone(&element.field);
                    let dt = match node.field().data_type() {
                        ir::IrType::LargeList(_) => DataType::LargeList(item),
                        ir::IrType::ListView(_) => DataType::ListView(item),
                        ir::IrType::LargeListView(_) => DataType::LargeListView(item),
                        ir::IrType::FixedSizeList(_, n) => DataType::FixedSizeList(
                            item,
                            i32::try_from(*n).map_err(|_| {
                                ParquetError::invalid_input(
                                    "fixed-size list length exceeds i32::MAX",
                                )
                            })?,
                        ),
                        _ => DataType::List(item),
                    };
                    out.push(Self {
                        field: wrap_field(node.field(), dt),
                        rep_level: node.rep_level(),
                        def_level: node.def_level(),
                        nullable: node.nullable(),
                        kind: ParquetFieldKind::List {
                            element: Box::new(element),
                        },
                        lossy: node.lossy(),
                    });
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
                            vec![Arc::clone(&key.field), Arc::clone(&value.field)].into(),
                        ),
                    );
                    out.push(Self {
                        field: wrap_field(node.field(), DataType::Map(entries, map.sorted)),
                        rep_level: node.rep_level(),
                        def_level: node.def_level(),
                        nullable: node.nullable(),
                        kind: ParquetFieldKind::Map {
                            key: Box::new(key),
                            value: Box::new(value),
                        },
                        lossy: node.lossy(),
                    });
                }
            }
        }
        Ok(out.pop().expect("root field built"))
    }

    /// The Arrow field: name, type the decoder produces, nullability, and metadata.
    #[inline]
    pub fn field(&self) -> &FieldRef {
        &self.field
    }

    /// The Arrow type the decoder produces.
    #[inline]
    pub fn data_type(&self) -> &DataType {
        self.field.data_type()
    }

    /// The repetition level.
    #[inline]
    pub fn rep_level(&self) -> i16 {
        self.rep_level
    }

    /// The definition level.
    #[inline]
    pub fn def_level(&self) -> i16 {
        self.def_level
    }

    /// Whether the Parquet field itself is optional.
    #[inline]
    pub fn nullable(&self) -> bool {
        self.nullable
    }

    /// The shape and children of this field.
    #[inline]
    pub fn kind(&self) -> &ParquetFieldKind {
        &self.kind
    }

    /// Dropped component for lossy target types, if any.
    #[inline]
    pub fn lossy(&self) -> Option<LossyTarget> {
        self.lossy
    }

    /// Appends the leaf columns under this field to `out`, in schema order.
    pub fn leaves(&self, out: &mut Vec<usize>) {
        match &self.kind {
            ParquetFieldKind::Primitive { leaf } => out.push(*leaf),
            ParquetFieldKind::Struct { children } => {
                for child in children {
                    child.leaves(out);
                }
            }
            ParquetFieldKind::List { element } => element.leaves(out),
            ParquetFieldKind::Map { key, value } => {
                key.leaves(out);
                value.leaves(out);
            }
        }
    }

    fn record_leaves(&self, root: usize, info: &mut [Option<(FieldRef, usize)>]) {
        match &self.kind {
            ParquetFieldKind::Primitive { leaf } => {
                if let Some(slot) = info.get_mut(*leaf) {
                    *slot = Some((Arc::clone(&self.field), root));
                }
            }
            ParquetFieldKind::Struct { children } => {
                for child in children {
                    child.record_leaves(root, info);
                }
            }
            ParquetFieldKind::List { element } => element.record_leaves(root, info),
            ParquetFieldKind::Map { key, value } => {
                key.record_leaves(root, info);
                value.record_leaves(root, info);
            }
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
            .map(ParquetField::from_ir)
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
                .map(|f| Arc::clone(&f.field))
                .collect::<Vec<_>>(),
            metadata,
        ));
        let mut leaf_info = vec![None; inner.num_parquet_leaves()];
        for (root, field) in fields.iter().enumerate() {
            field.record_leaves(root, &mut leaf_info);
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

/// Converts the Parquet schema `schema` of a file with optional key-value metadata.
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

/// Converts the Parquet schema `schema` to `requested`, matching fields via `matching`.
pub fn parquet_to_arrow_requested(
    schema: &SchemaDescriptor,
    requested: &Schema,
    matching: FieldMatching,
) -> Result<ArrowSchemaMapping> {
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
