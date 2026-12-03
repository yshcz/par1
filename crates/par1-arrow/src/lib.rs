//! Shared Arrow ↔ Parquet mapping: schema conversion, nested level
//! computation, leaf column splitting, and dictionary/REE normalization.
//!
//! - [`schema`]: bidirectional Arrow ↔ Parquet schema conversion.
//! - [`nested`]: definition and repetition level computation ([`Levels`]) for
//!   nested Arrow columns.
//! - [`leaf`]: splitting Arrow columns into leaf inputs ([`LeafColumn`]).
//! - [`dict_input`]: Arrow `DictionaryArray` and `RunArray` normalization and
//!   dictionary remapping caches.

pub mod convert;
pub mod dict_input;
pub mod leaf;
pub mod nested;
#[cfg(feature = "reader")]
pub mod reader;
pub mod schema;
#[cfg(feature = "writer")]
pub mod writer;

mod arrow_to_ir;
pub use arrow_to_ir::{schema_from_arrow, schema_hint, type_from_arrow_checked};

pub use leaf::LeafColumn;
pub use nested::Levels;

/// Borrows a validity mask from Arrow, omitting an absent or all-valid bitmap.
/// Use [`par1_ir::Mask::window`] to select rows relative to the array.
#[must_use]
pub(crate) fn mask(nulls: Option<&arrow_buffer::NullBuffer>) -> Option<par1_ir::Mask<'_>> {
    nulls.filter(|n| n.null_count() != 0).map(|n| {
        par1_ir::Mask::with_valid(n.validity(), n.offset(), n.len(), n.len() - n.null_count())
            .expect("Arrow null buffer bounds match its bitmap")
    })
}

#[cfg(test)]
mod tests {
    use super::mask;
    use arrow_buffer::NullBuffer;

    #[test]
    fn mask_omits_all_valid_and_preserves_sliced_offsets() {
        assert!(mask(None).is_none());
        assert!(mask(Some(&NullBuffer::new_valid(9))).is_none());
        let nulls = NullBuffer::from(vec![true, false, true, true, false, true]);
        let nulls = nulls.slice(1, 5);
        let mask = mask(Some(&nulls)).unwrap();
        assert_eq!(mask.known_valid_count(), Some(3));
        let window = mask.window(1, 3).unwrap();
        assert_eq!(window.valid_runs().collect::<Vec<_>>(), [(0, 2)]);
        assert!(mask.window(4, 2).is_err());
    }
}
