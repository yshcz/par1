//! Writer-side geospatial schema, per-column validation, and encoder state
//! combining Parquet logical types, IR geospatial annotations, and frozen
//! [`CrsMetadata`].

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_format::types::{LogicalType, PhysicalType};
use par1_ir::geospatial::crs::projjson_kv_key;
use par1_ir::geospatial::{GeospatialRef, GeospatialType, ResolvedGeospatialType};
use par1_ir::schema::IrField;

use super::crs::{CrsMetadata, resolve_geospatial};

/// Returns whether `descr` carries a Parquet `GEOMETRY` or `GEOGRAPHY` logical
/// type (without cloning its CRS string).
#[inline]
fn has_parquet_geospatial_logical_type(descr: &ColumnDescriptor) -> bool {
    matches!(
        descr.logical_type(),
        Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
    )
}

/// Returns whether `descr` is an unannotated Parquet `BYTE_ARRAY` column
/// (no logical or converted type).
pub(crate) fn is_unannotated_binary_parquet(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::BYTE_ARRAY
        && descr.logical_type().is_none()
        && descr.converted_type().is_none()
}

/// Returns whether `descr` is a Parquet geospatial `BYTE_ARRAY` column
/// (`LogicalType::Geometry` or `LogicalType::Geography`) without a conflicting
/// legacy converted type.
fn is_geospatial_parquet(descr: &ColumnDescriptor) -> bool {
    descr.physical_type() == PhysicalType::BYTE_ARRAY
        && descr.converted_type().is_none()
        && has_parquet_geospatial_logical_type(descr)
}

/// Returns whether a non-geospatial `(field, descr)` pair can safely accept
/// incoming geospatial leaves (binary IR storage writing to an unannotated
/// Parquet `BYTE_ARRAY` column).
pub(crate) fn accepts_observed_geospatial(field: &IrField, descr: &ColumnDescriptor) -> bool {
    field.data_type().is_binary_storage() && is_unannotated_binary_parquet(descr)
}

/// Validates storage-type compatibility whenever either `field` or `descr`
/// declares a geospatial logical type.
///
/// - Any IR or Parquet geospatial column requires `Binary`, `LargeBinary`, or
///   `BinaryView` IR storage (looking through dictionary wrappers).
/// - A Parquet geospatial logical type requires `BYTE_ARRAY` with no
///   conflicting converted type.
/// - A geospatial IR field targeting a non-geospatial Parquet column requires
///   unannotated `BYTE_ARRAY` (rejecting `STRING`, `JSON`, `BSON`, `DECIMAL`,
///   `ENUM`, and non-`BYTE_ARRAY` physical types).
pub(crate) fn validate_geospatial_storage(field: &IrField, descr: &ColumnDescriptor) -> Result<()> {
    let has_pq_geo = has_parquet_geospatial_logical_type(descr);
    let has_ir_geo = field.data_type().is_geospatial();
    if !has_pq_geo && !has_ir_geo {
        return Ok(());
    }
    if !field.data_type().is_binary_storage() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Geospatial column '{}' requires Binary, LargeBinary, or BinaryView storage, found {}",
            descr.path(),
            field.data_type(),
        )));
    }
    if has_pq_geo {
        validate_parquet_geospatial_descr(descr)?;
    } else if !is_unannotated_binary_parquet(descr) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Geospatial field '{}' cannot be written to Parquet column '{}' of physical type {}, logical type {:?}, converted type {:?}",
            field.name(),
            descr.path(),
            descr.physical_type(),
            descr.logical_type(),
            descr.converted_type(),
        )));
    }
    Ok(())
}

fn validate_parquet_geospatial_descr(descr: &ColumnDescriptor) -> Result<()> {
    if !is_geospatial_parquet(descr) {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Geospatial column '{}' requires BYTE_ARRAY without a conflicting converted type, found {} ({:?})",
            descr.path(),
            descr.physical_type(),
            descr.converted_type(),
        )));
    }
    Ok(())
}

/// Effective geospatial metadata, resolved CRS/algorithm, and frozen
/// [`CrsMetadata`] for a single Parquet leaf column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GeospatialColumn {
    declared_type: Option<GeospatialType>,
    resolved_type: ResolvedGeospatialType,
    crs_metadata: Option<Arc<CrsMetadata>>,
}

impl GeospatialColumn {
    /// Resolves and validates geospatial metadata for a single standalone leaf
    /// column (such as [`ColumnEncoder::try_new`](crate::ColumnEncoder::try_new)).
    ///
    /// Returns `Ok(None)` without heap allocation when neither `descr` nor
    /// `ir_geo` declares geospatial metadata.
    pub(crate) fn try_new(
        field: &IrField,
        descr: &ColumnDescriptor,
        metadata: &[KeyValue],
    ) -> Result<Option<Self>> {
        if !has_parquet_geospatial_logical_type(descr) && !field.data_type().is_geospatial() {
            return Ok(None);
        }
        validate_geospatial_storage(field, descr)?;
        let pq_geo = descr
            .logical_type()
            .and_then(GeospatialRef::from_logical_type);
        let crs_metadata = CrsMetadata::from_metadata(metadata).map(Arc::new);
        let col = resolve_leaf_column(pq_geo, Some(field), descr, crs_metadata.as_ref())?
            .expect("checked pq_geo or ir_geo is Some");
        Ok(Some(col))
    }

    /// Resolved geospatial type (Parquet logical type taking precedence over
    /// the IR declaration).
    #[inline]
    #[must_use]
    pub(crate) fn resolved_type(&self) -> &ResolvedGeospatialType {
        &self.resolved_type
    }

    /// Validates that an incoming `candidate` annotation is compatible with
    /// this column under its frozen [`CrsMetadata`].
    pub(crate) fn validate(
        &self,
        candidate: GeospatialRef<'_>,
        label: impl fmt::Display,
    ) -> Result<()> {
        // Fast path: identical raw declaration already passed construction
        // checks under the same `self.crs_metadata` (including known-algorithm
        // and duplicate-key enforcement).
        if self.declared_type.as_ref().map(GeospatialType::as_ref) == Some(candidate) {
            return Ok(());
        }
        let resolved = resolve_geospatial(self.crs_metadata.as_deref(), candidate, &label)?;
        if !self.resolved_type.is_compatible_with(&resolved) {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Incompatible geospatial metadata for {label}: writer expects {:?}, input has {candidate}",
                self.resolved_type,
            )));
        }
        Ok(())
    }
}

/// Per-column-encoder geospatial validation and chunk-tracking state.
///
/// Makes mutually exclusive encoder roles explicit: non-binary columns and
/// annotated non-geospatial Parquet columns (such as `STRING`, `JSON`, `BSON`,
/// or `DECIMAL`) reject geospatial leaves, declared geospatial columns
/// validate against their frozen [`GeospatialColumn`], and unannotated plain
/// binary columns track the spatial semantics observed on incoming non-empty
/// leaves so splicing through a plain encoder cannot silently drop geospatial
/// metadata.
#[derive(Debug)]
pub(crate) enum GeospatialState {
    Disabled,
    Declared(GeospatialColumn),
    PlainBinary {
        crs_metadata: Option<Arc<CrsMetadata>>,
        observed: Option<ResolvedGeospatialType>,
    },
}

impl GeospatialState {
    /// Builds state for a standalone column encoder from its resolved
    /// [`GeospatialColumn`] (if any), leaf field/descriptor compatibility, and
    /// initial file metadata.
    pub(crate) fn new_standalone(
        column: Option<GeospatialColumn>,
        field: &IrField,
        descr: &ColumnDescriptor,
        metadata: &[KeyValue],
    ) -> Self {
        if let Some(col) = column {
            debug_assert!(field.data_type().is_binary_storage());
            Self::Declared(col)
        } else if accepts_observed_geospatial(field, descr) {
            Self::PlainBinary {
                crs_metadata: CrsMetadata::from_metadata(metadata).map(Arc::new),
                observed: None,
            }
        } else {
            Self::Disabled
        }
    }

    /// Builds state for one leaf of a schema encoder set, sharing
    /// `shared_crs_metadata` across unannotated plain binary columns.
    pub(crate) fn new_with_shared_crs(
        column: Option<GeospatialColumn>,
        field: &IrField,
        descr: &ColumnDescriptor,
        shared_crs_metadata: Option<Arc<CrsMetadata>>,
    ) -> Self {
        if let Some(col) = column {
            debug_assert!(field.data_type().is_binary_storage());
            Self::Declared(col)
        } else if accepts_observed_geospatial(field, descr) {
            Self::PlainBinary {
                crs_metadata: shared_crs_metadata,
                observed: None,
            }
        } else {
            Self::Disabled
        }
    }

    /// Validates an incoming leaf's geospatial annotation without mutating
    /// chunk state.
    ///
    /// For [`Self::PlainBinary`], returns the resolved type so callers can
    /// record it on non-empty row ranges (and reuse it across row-group
    /// splits) without re-parsing CRS metadata.
    pub(crate) fn validate_leaf(
        &self,
        candidate: GeospatialRef<'_>,
        label: impl fmt::Display,
    ) -> Result<Option<ResolvedGeospatialType>> {
        match self {
            Self::Disabled => Err(ParquetError::invalid_input_fmt(format_args!(
                "Geospatial metadata is not supported for {label}: target column must be unannotated binary or geospatial",
            ))),
            Self::Declared(col) => {
                col.validate(candidate, label)?;
                Ok(None)
            }
            Self::PlainBinary {
                crs_metadata,
                observed,
            } => {
                let resolved = resolve_geospatial(crs_metadata.as_deref(), candidate, &label)?;
                if let Some(existing) = observed
                    && !existing.is_compatible_with(&resolved)
                {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Incompatible geospatial metadata for {label}: chunk already observed {existing:?}, leaf has {candidate}",
                    )));
                }
                Ok(Some(resolved))
            }
        }
    }

    /// Records the observed geospatial type for the active chunk of a
    /// [`Self::PlainBinary`] encoder when non-empty rows are written.
    pub(crate) fn observe(
        &mut self,
        pre_resolved: Option<Cow<'_, ResolvedGeospatialType>>,
        leaf_geo: Option<GeospatialRef<'_>>,
        label: impl fmt::Display,
    ) -> Result<()> {
        if let Self::PlainBinary {
            crs_metadata,
            observed,
        } = self
            && observed.is_none()
        {
            if let Some(resolved) = pre_resolved {
                *observed = Some(resolved.into_owned());
            } else if let Some(leaf_geo) = leaf_geo {
                *observed = Some(resolve_geospatial(
                    crs_metadata.as_deref(),
                    leaf_geo,
                    label,
                )?);
            }
        }
        Ok(())
    }

    /// Returns the chunk's resolved geospatial type for
    /// [`ColumnCloseResult`](crate::ColumnCloseResult) and resets per-chunk
    /// observation state for the next row group.
    pub(crate) fn finish_chunk(&mut self) -> Option<ResolvedGeospatialType> {
        match self {
            Self::Disabled => None,
            Self::Declared(col) => Some(col.resolved_type().clone()),
            Self::PlainBinary { observed, .. } => observed.take(),
        }
    }

    #[cfg(test)]
    pub(crate) fn plain_binary_crs_metadata(&self) -> Option<&Arc<CrsMetadata>> {
        match self {
            Self::PlainBinary { crs_metadata, .. } => crs_metadata.as_ref(),
            Self::Disabled | Self::Declared(_) => None,
        }
    }
}

/// Precomputed file-level geospatial column schema and frozen CRS metadata
/// shared across column encoders and file framing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GeospatialSchema {
    leaves: Box<[Option<GeospatialColumn>]>,
    crs_metadata: Option<Arc<CrsMetadata>>,
    referenced_crs_keys: Box<[String]>,
}

impl GeospatialSchema {
    /// Resolves and validates geospatial metadata for every flattened IR leaf
    /// and Parquet column against initial file `metadata`.
    ///
    /// Returns `Ok(None)` without heap allocation when neither `leaves` nor
    /// `parquet` declares any geospatial column.
    pub(crate) fn try_new(
        leaves: &[&IrField],
        parquet: &SchemaDescriptor,
        metadata: &[KeyValue],
    ) -> Result<Option<Self>> {
        if leaves.len() != parquet.num_columns() {
            return Err(ParquetError::general_fmt(format_args!(
                "Input schema maps to {} leaf columns but Parquet schema has {}",
                leaves.len(),
                parquet.num_columns(),
            )));
        }
        build_from_pairs(
            parquet.num_columns(),
            parquet
                .columns()
                .iter()
                .zip(leaves.iter().copied())
                .map(|(descr, field)| (descr.as_ref(), Some(field))),
            metadata,
        )
    }

    /// Resolves and validates geospatial metadata from a Parquet
    /// [`SchemaDescriptor`] alone (used by low-level file framers without an
    /// accompanying `IrSchema`).
    ///
    /// Returns `Ok(None)` without heap allocation when `parquet` contains no
    /// geospatial columns.
    pub(crate) fn try_from_parquet(
        parquet: &SchemaDescriptor,
        metadata: &[KeyValue],
    ) -> Result<Option<Self>> {
        build_from_pairs(
            parquet.num_columns(),
            parquet.columns().iter().map(|descr| (descr.as_ref(), None)),
            metadata,
        )
    }

    /// Returns the geospatial metadata for leaf `index`, or `None` if that
    /// leaf is non-geospatial or out of range.
    #[inline]
    #[must_use]
    pub(crate) fn leaf(&self, index: usize) -> Option<&GeospatialColumn> {
        self.leaves.get(index).and_then(Option::as_ref)
    }

    /// Frozen CRS metadata shared across the schema's leaf columns (and any
    /// sibling plain binary encoders), or `None` when initial file metadata
    /// contained neither JSON objects nor duplicate keys.
    #[inline]
    #[must_use]
    pub(crate) fn crs_metadata(&self) -> Option<&Arc<CrsMetadata>> {
        self.crs_metadata.as_ref()
    }

    /// Validates a pre-encoded chunk's resolved geospatial type for leaf
    /// `index`.
    pub(crate) fn validate_chunk(
        &self,
        index: usize,
        chunk_type: &ResolvedGeospatialType,
        label: impl fmt::Display,
    ) -> Result<()> {
        let slot = self.leaves.get(index).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "Geospatial leaf index {index} out of bounds for schema with {} leaves",
                self.leaves.len(),
            ))
        })?;
        if let Some(col) = slot
            && !col.resolved_type.is_compatible_with(chunk_type)
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "geospatial CRS mismatch for column '{label}': file expects {:?}, chunk was encoded with {chunk_type:?}",
                col.resolved_type,
            )));
        }
        Ok(())
    }

    /// Returns whether `key` is referenced via `"projjson:<key>"` by any leaf
    /// in this schema (Parquet logical type or IR declaration).
    #[inline]
    #[must_use]
    pub(crate) fn references_crs_key(&self, key: &str) -> bool {
        self.referenced_crs_keys
            .iter()
            .any(|existing| existing == key)
    }
}

fn build_from_pairs<'a>(
    num_columns: usize,
    pairs: impl Clone + Iterator<Item = (&'a ColumnDescriptor, Option<&'a IrField>)>,
    metadata: &[KeyValue],
) -> Result<Option<GeospatialSchema>> {
    let has_geo = pairs.clone().any(|(descr, ir_field)| {
        ir_field.is_some_and(|field| field.data_type().is_geospatial())
            || has_parquet_geospatial_logical_type(descr)
    });
    if !has_geo {
        return Ok(None);
    }

    let crs_metadata = CrsMetadata::from_metadata(metadata).map(Arc::new);
    let mut referenced_crs_keys = Vec::new();
    let mut leaves = Vec::with_capacity(num_columns);
    for (descr, ir_field) in pairs {
        let pq_geo = descr
            .logical_type()
            .and_then(GeospatialRef::from_logical_type);
        let ir_geo = ir_field.and_then(|field| field.data_type().geospatial_ref());
        push_projjson_key(&mut referenced_crs_keys, pq_geo);
        push_projjson_key(&mut referenced_crs_keys, ir_geo);
        let col = resolve_leaf_column(pq_geo, ir_field, descr, crs_metadata.as_ref())?;
        leaves.push(col);
    }

    Ok(Some(GeospatialSchema {
        leaves: leaves.into_boxed_slice(),
        crs_metadata,
        referenced_crs_keys: referenced_crs_keys.into_boxed_slice(),
    }))
}

fn push_projjson_key(keys: &mut Vec<String>, geo: Option<GeospatialRef<'_>>) {
    if let Some(key) = geo.and_then(|g| projjson_kv_key(g.crs()))
        && !keys.iter().any(|existing| existing == key)
    {
        keys.push(key.to_owned());
    }
}

fn resolve_leaf_column(
    pq_geo: Option<GeospatialRef<'_>>,
    ir_field: Option<&IrField>,
    descr: &ColumnDescriptor,
    crs_metadata: Option<&Arc<CrsMetadata>>,
) -> Result<Option<GeospatialColumn>> {
    let ir_geo = ir_field.and_then(|field| field.data_type().geospatial_ref());
    if pq_geo.is_none() && ir_geo.is_none() {
        return Ok(None);
    }
    match ir_field {
        Some(field) => validate_geospatial_storage(field, descr)?,
        None => validate_parquet_geospatial_descr(descr)?,
    }
    let pq_resolved = pq_geo
        .map(|g| {
            resolve_geospatial(
                crs_metadata.map(Arc::as_ref),
                g,
                format_args!("column '{}'", descr.path()),
            )
        })
        .transpose()?;
    let ir_resolved = ir_geo
        .map(|g| {
            resolve_geospatial(
                crs_metadata.map(Arc::as_ref),
                g,
                format_args!("column '{}'", descr.path()),
            )
        })
        .transpose()?;
    if let (Some(pq_r), Some(ir_r)) = (pq_resolved.as_ref(), ir_resolved.as_ref())
        && !pq_r.is_compatible_with(ir_r)
    {
        let pq_raw = pq_geo.expect("pq_resolved is Some");
        let ir_raw = ir_geo.expect("ir_resolved is Some");
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Incompatible geospatial metadata for column '{}': Parquet schema specifies {pq_raw}, input field specifies {ir_raw}",
            descr.path(),
        )));
    }
    Ok(pq_resolved
        .or(ir_resolved)
        .map(|resolved_type| GeospatialColumn {
            declared_type: ir_geo.or(pq_geo).map(GeospatialRef::to_owned),
            resolved_type,
            crs_metadata: crs_metadata.cloned(),
        }))
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{LogicalType, PhysicalType, Repetition};
    use par1_ir::schema::IrType;

    use super::*;

    fn single_geo_schema(crs: Option<&str>) -> SchemaDescriptor {
        SchemaDescriptor::new(
            GroupType::builder("root")
                .with_fields(vec![
                    PrimitiveType::builder("g", PhysicalType::BYTE_ARRAY)
                        .with_repetition(Repetition::REQUIRED)
                        .with_logical_type(LogicalType::geometry(crs.map(str::to_owned)))
                        .build()
                        .unwrap()
                        .into(),
                ])
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn geospatial_column_binds_its_own_crs_and_validates_bounds() {
        let projjson_3857 = r#"{"type":"ProjectedCRS","id":{"authority":"EPSG","code":3857}}"#;
        let projjson_4326 = r#"{"type":"GeographicCRS","id":{"authority":"EPSG","code":4326}}"#;

        let pq = single_geo_schema(Some("projjson:local"));
        let ir_local = GeospatialType::geometry(Some("projjson:local".to_owned()));
        let ir_field = IrField::new(
            "g",
            IrType::geometry(Some("projjson:local".to_owned())),
            false,
        );
        let kv_3857 = [KeyValue::new(
            "local".to_owned(),
            Some(projjson_3857.to_owned()),
        )];
        let kv_4326 = [KeyValue::new(
            "local".to_owned(),
            Some(projjson_4326.to_owned()),
        )];

        let col_a = GeospatialColumn::try_new(&ir_field, pq.column(0), &kv_3857)
            .unwrap()
            .unwrap();
        let col_b = GeospatialColumn::try_new(&ir_field, pq.column(0), &kv_4326)
            .unwrap()
            .unwrap();

        // Same raw declaration is accepted under its own frozen metadata, while
        // a concrete EPSG:4326 candidate is rejected by the EPSG:3857 column.
        col_a.validate(ir_local.as_ref(), "g").unwrap();
        col_b.validate(ir_local.as_ref(), "g").unwrap();
        assert!(matches!(
            col_a
                .validate(
                    GeospatialType::geometry(Some("EPSG:4326".to_owned())).as_ref(),
                    "g",
                )
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
        assert!(
            !col_a
                .resolved_type()
                .is_compatible_with(col_b.resolved_type())
        );

        // Out-of-bounds leaf indices fail with InvalidInput on validate_chunk.
        let schema_a = GeospatialSchema::try_from_parquet(&pq, &kv_3857)
            .unwrap()
            .unwrap();
        assert!(schema_a.leaf(0).is_some());
        assert!(schema_a.leaf(1).is_none());
        assert!(schema_a.references_crs_key("local"));
        assert!(!schema_a.references_crs_key("other"));
        assert!(matches!(
            schema_a
                .validate_chunk(1, col_a.resolved_type(), "g")
                .unwrap_err()
                .kind(),
            ParquetErrorKind::InvalidInput(_)
        ));
    }

    #[test]
    fn default_crs_schema_skips_crs_metadata_and_disabled_state_rejects_geo_leaf() {
        let pq_default = single_geo_schema(None);
        let non_json_kv = [KeyValue::new(
            "ARROW:schema".to_owned(),
            Some("/////w==".to_owned()),
        )];
        let schema = GeospatialSchema::try_from_parquet(&pq_default, &non_json_kv)
            .unwrap()
            .unwrap();
        assert!(schema.crs_metadata().is_none());

        let disabled = GeospatialState::Disabled;
        let err = disabled
            .validate_leaf(GeospatialType::geometry(None).as_ref(), "column 'id'")
            .unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }
}
