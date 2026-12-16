//! Arrow wrapper around [`par1_writer::WriteLeaf`] for parallel column encoding.

use std::cell::RefCell;
use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field};
use par1_format::errors::Result;
use par1_ir::levels::Levels;
use par1_writer::{WriteLeaf, shred_column};

use super::input::{
    AllocIdTable, ArrayInput, check_no_encoded_nested, incompatible, types_compatible,
};
use crate::arrow_to_ir::field_from_arrow;
use crate::schema::depth::check_depth;

thread_local! {
    static LEAF_ALLOC_IDS: RefCell<AllocIdTable> = RefCell::new(AllocIdTable::default());
}

/// Prepared input for one Parquet leaf column shredded from an Arrow array.
///
/// Shares only its own pinned leaf payload buffers across open pages and keeps
/// any nested definition/repetition [`Levels`].
#[derive(Debug, Clone)]
pub struct LeafColumn {
    pub(super) inner: WriteLeaf,
    data_type: DataType,
}

impl LeafColumn {
    /// Splits `array`, a column of `field`, into its Parquet leaf columns in
    /// schema order.
    ///
    /// Uses a thread-local [`AllocIdTable`] to preserve dictionary buffer
    /// identity across repeated calls on the same thread; pass a shared
    /// [`AllocIdTable`] via [`Self::compute_with`] when dispatching successive
    /// batches across different worker threads.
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
        LEAF_ALLOC_IDS.with(|cell| Self::compute_with(field, array, &mut cell.borrow_mut()))
    }

    /// Like [`Self::compute`], reusing caller-supplied allocation identities in
    /// `allocs` so repeated dictionary batches keep cached table identity even
    /// across worker threads.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::compute`].
    pub fn compute_with(
        field: &Field,
        array: &ArrayRef,
        allocs: &mut AllocIdTable,
    ) -> Result<Vec<Self>> {
        check_depth([field.data_type(), array.data_type()])?;
        if !types_compatible(field.data_type(), array.data_type()) {
            return Err(incompatible(field, array.data_type()));
        }
        check_no_encoded_nested(field.data_type())?;
        check_no_encoded_nested(array.data_type())?;
        let ir_field = field_from_arrow(field)?;
        let data = array.to_data();
        let leaves = shred_column(&ir_field, ArrayInput::new(&data), allocs, true)?;
        let mut arrow_types = Vec::with_capacity(leaves.len());
        collect_leaf_types(array.data_type(), &mut arrow_types);
        debug_assert_eq!(leaves.len(), arrow_types.len());
        Ok(leaves
            .into_iter()
            .zip(arrow_types)
            .map(|(inner, data_type)| Self { inner, data_type })
            .collect())
    }

    /// The number of top-level rows in this leaf.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if this leaf has no rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Definition and repetition levels for a nested leaf, or `None` when flat.
    #[inline]
    #[must_use]
    pub fn levels(&self) -> Option<&Arc<Levels>> {
        self.inner.levels()
    }

    /// Deferred validation error recorded while shredding a nested column, if any.
    #[inline]
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.inner.error()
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
