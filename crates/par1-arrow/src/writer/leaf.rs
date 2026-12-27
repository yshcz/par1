//! Arrow wrapper around [`par1_writer::WriteLeaf`] for parallel column encoding.

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field};
use par1_format::errors::Result;
use par1_writer::levels::Levels;
use par1_writer::{ShredMode, WriteLeaf, shred_column_with_mode};

use super::input::{ArrayInput, check_no_encoded_nested, incompatible, types_compatible};
use crate::schema::arrow_to_ir::write_field_from_arrow;
use crate::schema::depth::check_depth;

#[derive(Debug, Clone)]
pub(super) enum LeafState {
    Ready(WriteLeaf),
    Error { message: String, rows: usize },
}

/// Prepared input for one Parquet leaf column shredded from an Arrow array.
///
/// Produced in Parquet schema order by [`Self::compute`] and passed to
/// [`ColumnEncoder::write`](super::ColumnEncoder::write) for column-parallel
/// encoding. Each `LeafColumn` pins only its own leaf payload buffers (never
/// sibling columns) and retains definition/repetition [`Levels`] for nested
/// inputs.
///
/// Structural and type errors (type mismatches, unsupported types, or
/// excessive nesting depth) fail [`Self::compute`] immediately. By contrast,
/// nulls encountered in a non-nullable field or in a reached non-nullable
/// descendant are deferred onto the affected leaf (inspectable via
/// [`Self::error`]) so sibling leaves still finish shredding; passing such a
/// leaf to [`ColumnEncoder::write`](super::ColumnEncoder::write) returns
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// with the column path while leaving an open encoder usable.
#[derive(Debug, Clone)]
pub struct LeafColumn {
    pub(super) state: LeafState,
    data_type: DataType,
}

impl LeafColumn {
    /// Splits `array`, a column of `field`, into its Parquet leaf columns in
    /// schema order.
    ///
    /// Nulls in a non-nullable `field`, or in a reached non-nullable descendant
    /// field, are recorded on the affected leaf and reported when passed to
    /// [`super::ColumnEncoder::write`].
    ///
    /// # Errors
    ///
    /// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if
    /// `array`'s type is incompatible with `field` or exceeds the supported
    /// nesting depth, and [`par1_format::errors::ParquetErrorKind::NYI`] for
    /// types this writer cannot encode yet.
    pub fn compute(field: &Field, array: &ArrayRef) -> Result<Vec<Self>> {
        check_depth([field.data_type(), array.data_type()])?;
        if !types_compatible(field.data_type(), array.data_type()) {
            return Err(incompatible(field, array.data_type()));
        }
        check_no_encoded_nested(field.data_type())?;
        check_no_encoded_nested(array.data_type())?;
        let ir_field = write_field_from_arrow(field)?;
        let data = array.to_data();
        let rows = data.len();
        let leaves = shred_column_with_mode(
            &ir_field,
            ArrayInput::with_ir_type(&data, ir_field.data_type()),
            ShredMode::DeferRequiredNulls,
        )?;
        let mut arrow_types = Vec::with_capacity(leaves.len());
        collect_leaf_types(array.data_type(), &mut arrow_types);
        debug_assert_eq!(leaves.len(), arrow_types.len());
        Ok(leaves
            .into_iter()
            .zip(arrow_types)
            .map(|(leaf, data_type)| {
                let state = match leaf {
                    Ok(inner) => LeafState::Ready(inner),
                    Err(message) => LeafState::Error { message, rows },
                };
                Self { state, data_type }
            })
            .collect())
    }

    /// The number of top-level rows in this leaf.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.state {
            LeafState::Ready(inner) => inner.len(),
            LeafState::Error { rows, .. } => *rows,
        }
    }

    /// Returns `true` if this leaf has no rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Definition and repetition levels for a nested leaf, or `None` when flat.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> Option<&Arc<Levels>> {
        match &self.state {
            LeafState::Ready(inner) => inner.levels(),
            LeafState::Error { .. } => None,
        }
    }

    /// Deferred validation error recorded while shredding a nested column, if any.
    #[inline]
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        match &self.state {
            LeafState::Ready(_) => None,
            LeafState::Error { message, .. } => Some(message.as_str()),
        }
    }

    /// The original Arrow data type of the leaf array before normalization.
    #[inline]
    #[must_use]
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }
}

fn collect_leaf_types(data_type: &DataType, out: &mut Vec<DataType>) {
    match data_type {
        DataType::Struct(fields) => {
            for field in fields {
                collect_leaf_types(field.data_type(), out);
            }
        }
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => collect_leaf_types(field.data_type(), out),
        other => out.push(other.clone()),
    }
}
