//! Tabular row batches exchanged across `par1`.
//!
//! Within `par1-ir`, [`IrBatch`] is the top-level unit of data flowing out of
//! the reader, into the writer, and across row codecs or external adapters such
//! as `par1-arrow`. Each batch represents a chunk of rows by pairing a shared
//! [`IrSchema`] with one owned [`IrColumn`] per schema field.
//!
//! [`IrBatch::try_new`] checks schema compatibility, row counts, nullability,
//! and nesting depth on construction, so downstream consumers can read columns
//! directly without running a separate validation pass.

use std::sync::Arc;

use crate::buffer::{BufPool, RawBuf};
use crate::column::IrColumn;
use crate::error::{IrError, Result};
use crate::schema::IrSchema;

/// A shared [`IrSchema`] paired with owned [`IrColumn`] trees and a row count.
///
/// Construct a batch with [`Self::try_new`] (or [`Self::empty`] for zero rows).
/// Construction checks column count, per-column row counts, physical-to-logical
/// type conformance, nullability, and nesting depth, normalizing lazily sliced
/// all-valid bitmaps on non-nullable nodes to `None`.
///
/// Slice or split an existing batch in O(1) without copying payload buffers or
/// revalidating via [`Self::slice`], [`Self::into_slice`], and
/// [`Self::split_at`]. When a consumer finishes with a batch, pass it to
/// [`BufPool::recycle_batch`] to reclaim uniquely owned leaf allocations.
#[derive(Debug, Clone)]
pub struct IrBatch {
    schema: Arc<IrSchema>,
    columns: Vec<IrColumn>,
    row_count: usize,
}

impl IrBatch {
    /// Builds a batch after validating column count, row counts, field storage
    /// compatibility, fixed widths, map entry structure, non-nullable validity
    /// absence, and maximum nesting depth.
    ///
    /// Lazily sliced validity bitmaps that contain zero nulls on non-nullable
    /// owned nodes (outside shared dictionary value tables) are normalized to
    /// `None`. For dictionary columns, nullability checks key-level validity.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::LengthMismatch`] if the number of columns
    /// or any column's row count disagrees with `schema` / `row_count`, or
    /// [`crate::IrErrorKind::Invalid`] if any column does not conform to its
    /// schema field or exceeds [`crate::schema::MAX_TYPE_DEPTH`].
    pub fn try_new(
        schema: Arc<IrSchema>,
        mut columns: Vec<IrColumn>,
        row_count: usize,
    ) -> Result<Self> {
        if columns.len() != schema.len() {
            return Err(IrError::length_mismatch(
                "batch columns",
                schema.len(),
                columns.len(),
            ));
        }

        for (column, field) in columns.iter_mut().zip(schema.fields()) {
            if column.len() != row_count {
                return Err(IrError::length_mismatch(
                    "batch rows",
                    row_count,
                    column.len(),
                ));
            }
            column.validate_and_normalize_field(field)?;
        }
        Ok(Self {
            schema,
            columns,
            row_count,
        })
    }

    /// Creates a zero-row batch matching `schema`.
    ///
    /// # Errors
    ///
    /// Returns an error if any field exceeds [`crate::schema::MAX_TYPE_DEPTH`].
    pub fn empty(schema: Arc<IrSchema>) -> Result<Self> {
        let columns = schema
            .fields()
            .iter()
            .map(|f| IrColumn::empty_for_type(f.data_type()))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            schema,
            columns,
            row_count: 0,
        })
    }

    /// The schema.
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &IrSchema {
        &self.schema
    }

    /// The shared schema handle.
    #[inline]
    #[must_use]
    pub fn schema_arc(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    /// The columns, in schema order.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> &[IrColumn] {
        &self.columns
    }

    /// Column `index`, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn column(&self, index: usize) -> Option<&IrColumn> {
        self.columns.get(index)
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.row_count
    }

    /// Whether the batch has zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Narrows the batch to `offset..offset + len` by value in O(1) without
    /// copying payloads, promoting unshared buffers, or re-walking nested
    /// schemas.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `offset + len` overflows or
    /// exceeds [`Self::num_rows`].
    pub fn into_slice(self, offset: usize, len: usize) -> Result<Self> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.row_count)
        {
            return Err(IrError::row_range(
                "batch slice",
                offset,
                len,
                self.row_count,
            ));
        }

        if offset == 0 && len == self.row_count {
            return Ok(self);
        }

        let columns = self
            .columns
            .into_iter()
            .map(|column| column.into_slice(offset, len))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            schema: self.schema,
            columns,
            row_count: len,
        })
    }

    /// Clones and narrows the batch to `offset..offset + len` without copying
    /// payload buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `offset + len` overflows or
    /// exceeds [`Self::num_rows`].
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.row_count)
        {
            return Err(IrError::row_range(
                "batch slice",
                offset,
                len,
                self.row_count,
            ));
        }

        let columns = self
            .columns
            .iter()
            .map(|column| column.slice(offset, len))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            schema: Arc::clone(&self.schema),
            columns,
            row_count: len,
        })
    }

    /// Splits the batch into `[0, mid)` and `[mid, self.num_rows())` without
    /// copying payload buffers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `mid > self.num_rows()`.
    pub fn split_at(self, mid: usize) -> Result<(Self, Self)> {
        if mid > self.row_count {
            return Err(IrError::row_range("batch split", mid, 0, self.row_count));
        }
        let tail = self.slice(mid, self.row_count - mid)?;
        let head = self.into_slice(0, mid)?;
        Ok((head, tail))
    }

    /// Visits every backing [`RawBuf`] across all columns of this batch via
    /// [`IrColumn::visit_buffers`] without deduplicating shared allocations.
    pub fn visit_buffers(&self, f: &mut impl FnMut(&RawBuf)) {
        for column in &self.columns {
            column.visit_buffers(f);
        }
    }

    /// Consumes the batch into its shared schema, column vector, and row count.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (Arc<IrSchema>, Vec<IrColumn>, usize) {
        (self.schema, self.columns, self.row_count)
    }
}

impl BufPool {
    /// Consumes `batch` and reclaims uniquely owned leaf buffers into each
    /// top-level column's typed pool slots.
    pub fn recycle_batch(&mut self, batch: IrBatch) {
        for (col_idx, column) in batch.columns.into_iter().enumerate() {
            self.recycle_column(col_idx, column);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::{IrBuf, RawBuf};
    use crate::column::{DictKeys, Dictionary, IrData, SharedDict};
    use crate::offset::Offsets;
    use crate::schema::{DictKey, IrField, IrMap, IrType, MAX_TYPE_DEPTH};
    use crate::validity::Validity;
    use crate::values::{BinaryValues, Utf8Values};

    #[test]
    fn batch_slices_owned_columns_without_revalidating() {
        let schema = Arc::new(IrSchema::new(vec![IrField::new("x", IrType::Int32, false)]));
        let column = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec(vec![1, 2, 3])),
            0,
            3,
            None,
        )
        .unwrap();

        assert!(IrBatch::try_new(Arc::clone(&schema), vec![], 0).is_err());

        let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], 3)
            .unwrap()
            .into_slice(2, 1)
            .unwrap();

        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.column(0).unwrap().offset(), 2);
        assert!(Arc::ptr_eq(batch.schema_arc(), &schema));
    }

    #[test]
    fn rejects_type_nullability_utf8_and_depth_violations_at_construction() {
        let schema = Arc::new(IrSchema::new(vec![IrField::new("x", IrType::Int32, false)]));
        let wrong_type = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec(vec![1_i64])),
            0,
            1,
            None,
        )
        .unwrap();
        assert!(IrBatch::try_new(Arc::clone(&schema), vec![wrong_type], 1).is_err());

        let nulls = Validity::try_new(RawBuf::from_vec(vec![0_u8]), 0, 1).unwrap();
        let with_null =
            IrColumn::try_new(IrData::from_scalar(IrBuf::from_vec(vec![1])), 0, 1, nulls).unwrap();
        assert!(IrBatch::try_new(Arc::clone(&schema), vec![with_null], 1).is_err());

        // A lazily sliced window with zero actual nulls normalizes to `None`.
        let mixed = Validity::try_new(RawBuf::from_vec(vec![0b10_u8]), 0, 2).unwrap();
        let clean_slice = IrColumn::try_new(
            IrData::from_scalar(IrBuf::from_vec(vec![1, 2])),
            0,
            2,
            mixed,
        )
        .unwrap()
        .into_slice(1, 1)
        .unwrap();
        let batch = IrBatch::try_new(schema, vec![clean_slice], 1).unwrap();
        assert!(batch.column(0).unwrap().validity().is_none());

        // Binary payload cannot satisfy a Utf8 schema field.
        let offs = Offsets::try_new(IrBuf::from_vec(vec![0_i32, 1]), 0, 1).unwrap();
        let bin = IrColumn::from_binary(
            BinaryValues::try_new(offs.clone(), RawBuf::from_vec(vec![b'a'])).unwrap(),
            None,
        )
        .unwrap();
        let utf8_schema = Arc::new(IrSchema::new(vec![IrField::new("s", IrType::Utf8, false)]));
        assert!(IrBatch::try_new(Arc::clone(&utf8_schema), vec![bin], 1).is_err());
        let utf8 = IrColumn::from_utf8(
            Utf8Values::try_new(offs, RawBuf::from_vec(vec![b'a'])).unwrap(),
            None,
        )
        .unwrap();
        assert!(IrBatch::try_new(utf8_schema, vec![utf8], 1).is_ok());

        // Map requires a non-nullable two-field struct child.
        let map_schema = Arc::new(IrSchema::new(vec![IrField::new(
            "m",
            IrType::Map(Box::new(IrMap::new(
                "entries",
                IrField::new("k", IrType::Int32, false),
                IrField::new("v", IrType::Int32, true),
                false,
            ))),
            false,
        )]));
        let bad_entry = IrColumn::from_struct(
            vec![IrColumn::empty_for_type(&IrType::Int32).unwrap()],
            0,
            0,
            None,
        )
        .unwrap();
        let zero_offs = Offsets::try_new(IrBuf::from_vec(vec![0_i32]), 0, 0).unwrap();
        let bad_map = IrColumn::from_list(zero_offs, bad_entry, None).unwrap();
        assert!(IrBatch::try_new(map_schema, vec![bad_map], 0).is_err());

        // Dict key type mismatch is rejected.
        let values = SharedDict::new(IrColumn::empty_for_type(&IrType::Int32).unwrap());
        let dict_leaf = Dictionary::try_new(DictKeys::I32(IrBuf::empty()), values, 0, 0).unwrap();
        let dict_schema = Arc::new(IrSchema::new(vec![IrField::new(
            "d",
            IrType::Dict {
                key: DictKey::I16,
                value: Box::new(IrType::Int32),
                ordered: false,
            },
            true,
        )]));
        assert!(
            IrBatch::try_new(
                dict_schema,
                vec![IrColumn::from_dict(dict_leaf, None).unwrap()],
                0,
            )
            .is_err()
        );

        // Exceeding MAX_TYPE_DEPTH fails without stack overflow.
        let mut ty = IrType::Int32;
        let mut col = IrColumn::empty_for_type(&IrType::Int32).unwrap();
        for _ in 0..=MAX_TYPE_DEPTH {
            ty = IrType::Struct(vec![IrField::new("c", ty, false)].into_boxed_slice());
            col = IrColumn::from_struct(vec![col], 0, 0, None).unwrap();
        }
        let deep_schema = Arc::new(IrSchema::new(vec![IrField::new("r", ty, false)]));
        assert!(IrBatch::try_new(deep_schema, vec![col], 0).is_err());
    }

    #[test]
    fn zero_columns_can_hold_rows() {
        let schema = Arc::new(IrSchema::new(vec![]));
        let batch = IrBatch::try_new(schema, vec![], 5).unwrap();
        assert_eq!(batch.num_rows(), 5);
        assert_eq!(batch.num_columns(), 0);
    }

    #[test]
    fn recycle_batch_reclaims_unique_buffers_via_column_pool() {
        use crate::values::BinaryViews;

        let schema = Arc::new(IrSchema::new(vec![
            IrField::new("n", IrType::Int32, true),
            IrField::new("v", IrType::BinaryView, false),
            IrField::new("s", IrType::Int64, false),
        ]));

        let nums = vec![1_i32, 2, 3, 4];
        let nums_ptr = nums.as_ptr();

        let bits = vec![0b1011_u8];
        let bits_ptr = bits.as_ptr();

        let val = Validity::try_new(RawBuf::from_vec(bits), 0, 4).unwrap();

        let c0 = IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(nums), 0, 4, val).unwrap();

        let slab0 = RawBuf::from_vec(vec![b'a'; 32]);
        let slab0_ptr = slab0.as_bytes().as_ptr();
        let slab1 = RawBuf::from_vec(vec![b'b'; 32]);

        let views = vec![0_u128; 4];

        let leaf =
            BinaryViews::try_new(IrBuf::from_vec(views), Box::new([slab0, slab1]), 0, 4).unwrap();

        let c1 = IrColumn::from_binary_view(leaf, None).unwrap();
        let c2 = IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![9_i64; 4]), 0, 4, None)
            .unwrap();

        let pinned_c2 = c2.clone();

        let batch = IrBatch::try_new(schema, vec![c0, c1, c2], 4).unwrap();

        let mut pool = BufPool::new();
        pool.recycle_batch(batch);

        let r_nums: Vec<i32> = pool.column_mut(0).take_primary();
        let r_bits: Vec<u8> = pool.column_mut(0).take_validity();
        let r_slab: Vec<u8> = pool.column_mut(1).take_view_slab();
        let r_shared: Vec<i64> = pool.column_mut(2).take_primary();
        assert_eq!(r_nums.as_ptr(), nums_ptr);
        assert_eq!(r_bits.as_ptr(), bits_ptr);
        assert_eq!(r_slab.as_ptr(), slab0_ptr);
        assert_eq!(r_shared.capacity(), 0);

        drop(pinned_c2);
    }
}
