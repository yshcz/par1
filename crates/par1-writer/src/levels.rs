//! Definition and repetition levels and row-to-leaf slot mappings produced when
//! shredding nested columns for writing.

use std::sync::{Arc, OnceLock};

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::IrBuf;
use par1_ir::column::Scalar;
use par1_kernel::levels::skip_rows;

/// Width-erased offset buffer retained inside [`Layer::List`].
#[derive(Debug, Clone)]
pub enum ListOffsets {
    /// Signed 32-bit list offsets.
    I32(IrBuf<i32>),
    /// Signed 64-bit list offsets.
    I64(IrBuf<i64>),
}

impl ListOffsets {
    fn get(&self, index: usize) -> Option<usize> {
        match self {
            Self::I32(v) => v
                .as_slice()
                .get(index)
                .and_then(|&v| usize::try_from(v).ok()),
            Self::I64(v) => v
                .as_slice()
                .get(index)
                .and_then(|&v| usize::try_from(v).ok()),
        }
    }
}

/// Largest supported level; the next value is reserved for intermediate work.
pub const MAX_LEVEL: u8 = u8::MAX - 1;
const ROW_INDEX_STEP: usize = 256;

/// How a parent's slots map to its child's slots.
#[derive(Debug, Clone)]
pub enum Layer {
    /// Shared 32-bit or 64-bit offsets.
    List(Arc<ListOffsets>),
    /// Fixed number of elements per parent slot.
    Fixed(usize),
}

impl Layer {
    fn try_map(&self, slot: usize) -> Result<usize> {
        match self {
            Self::List(offsets) => offsets.get(slot),
            Self::Fixed(size) => slot.checked_mul(*size),
        }
        .ok_or_else(|| ParquetError::invalid_input("list slot does not have a child offset"))
    }

    /// Child slot at parent boundary `slot`.
    pub fn map(&self, slot: usize) -> usize {
        self.try_map(slot).expect("valid list slot")
    }
}

/// Levels of one nested leaf, and the mapping from top-level rows to its
/// physical leaf slots and level entries. Empty lists can have a level entry
/// without a leaf slot.
#[derive(Debug)]
pub struct Levels {
    /// Definition level per entry.
    pub def: Vec<u8>,
    /// Maximum definition level.
    pub max_def: u8,
    /// Maximum repetition level.
    pub max_rep: u8,
    /// Number of top-level rows.
    rows: usize,
    rep: Option<Arc<Vec<u8>>>,
    layers: Vec<Layer>,
    base: usize,
    row_index: OnceLock<Vec<usize>>,
}

fn monotone<T: Scalar + Ord + Default>(values: &IrBuf<T>) -> bool {
    let values = values.as_slice();
    values.first().is_some_and(|v| *v >= T::default()) && values.is_sorted()
}

impl Levels {
    /// Constructs levels and checks row starts, level maxima, and the
    /// top-down mapping. `base` is the first leaf slot of the input window.
    pub fn try_new(
        def: Vec<u8>,
        rep: Option<Arc<Vec<u8>>>,
        max_def: u8,
        max_rep: u8,
        rows: usize,
        layers: Vec<Layer>,
        base: usize,
    ) -> Result<Self> {
        if max_def > MAX_LEVEL || max_rep > MAX_LEVEL || def.iter().any(|&v| v > max_def) {
            return Err(ParquetError::invalid_input(
                "definition or repetition level exceeds maximum",
            ));
        }
        let valid_rows = match &rep {
            None => max_rep == 0 && def.len() == rows,
            Some(rep) => {
                let mut starts = 0;
                rep.len() == def.len()
                    && rep.first().is_none_or(|&v| v == 0)
                    && rep.iter().all(|&v| {
                        starts += usize::from(v == 0);
                        v <= max_rep
                    })
                    && starts == rows
            }
        };
        if !valid_rows {
            return Err(ParquetError::invalid_input(
                "level entries do not match the row count",
            ));
        }
        let (mut first, mut last) = (0, rows);
        for layer in &layers {
            let ordered = match layer {
                Layer::List(offsets) => match offsets.as_ref() {
                    ListOffsets::I32(values) => monotone(values),
                    ListOffsets::I64(values) => monotone(values),
                },
                Layer::Fixed(_) => true,
            };
            if !ordered {
                return Err(ParquetError::invalid_input(
                    "list offsets must be nonnegative and monotone",
                ));
            }
            first = layer.try_map(first)?;
            last = layer.try_map(last)?;
        }
        if first != base || last < base {
            return Err(ParquetError::invalid_input(
                "incorrect base for leaf slot mapping",
            ));
        }
        Ok(Self {
            def,
            max_def,
            max_rep,
            rows,
            rep,
            layers,
            base,
            row_index: OnceLock::new(),
        })
    }

    /// Constructs levels without re-checking `def`, `rep`, or `layers` in
    /// release builds.
    ///
    /// # Safety
    ///
    /// The arguments must satisfy every invariant checked by [`Self::try_new`]:
    /// `max_def <= MAX_LEVEL`, `max_rep <= MAX_LEVEL`, every entry in `def`
    /// is at most `max_def`, `rep` (when present) has the same length as
    /// `def`, starts with `0` when non-empty, has every entry at most
    /// `max_rep`, and contains exactly `rows` zeros, every list layer is
    /// non-negative and monotone, and mapping `0` and `rows` through `layers`
    /// yields `base` and at least `base`.
    ///
    /// # Panics
    ///
    /// With debug assertions enabled, panics if [`Self::try_new`] rejects the parts.
    #[track_caller]
    pub unsafe fn new_unchecked(
        def: Vec<u8>,
        rep: Option<Arc<Vec<u8>>>,
        max_def: u8,
        max_rep: u8,
        rows: usize,
        layers: Vec<Layer>,
        base: usize,
    ) -> Self {
        #[cfg(debug_assertions)]
        {
            Self::try_new(def, rep, max_def, max_rep, rows, layers, base)
                .expect("valid planner levels and slot mapping")
        }
        #[cfg(not(debug_assertions))]
        {
            Self {
                def,
                max_def,
                max_rep,
                rows,
                rep,
                layers,
                base,
                row_index: OnceLock::new(),
            }
        }
    }

    /// Repetition level per entry, when present.
    pub fn rep(&self) -> Option<&[u8]> {
        self.rep.as_deref().map(Vec::as_slice)
    }

    /// Top-level row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Start of row `row` in the leaf values, relative to the input window.
    /// `row == rows` yields its end boundary.
    pub fn slot(&self, row: usize) -> usize {
        assert!(row <= self.rows);
        self.layers.iter().fold(row, |slot, layer| layer.map(slot)) - self.base
    }

    /// Largest row in `from..=to` whose slot does not exceed `slot`.
    /// The caller must ensure that `from` meets that condition.
    pub fn last_row_at(&self, from: usize, to: usize, slot: usize) -> usize {
        assert!(from <= to && to <= self.rows);
        let (mut lo, mut hi) = (from, to);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.slot(mid) <= slot {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// Start of row `row` in the level entries, or the end when `row == rows`.
    pub fn level(&self, row: usize) -> usize {
        assert!(row <= self.rows);
        let Some(rep) = self.rep() else {
            return row;
        };
        match row {
            0 => return 0,
            row if row == self.rows => return rep.len(),
            _ => {}
        }
        let index = self.row_index.get_or_init(|| {
            let mut level = 0;
            (0..self.rows)
                .step_by(ROW_INDEX_STEP)
                .map(|_| {
                    let current = level;
                    level = skip_rows(rep, current, ROW_INDEX_STEP);
                    current
                })
                .collect()
        });
        skip_rows(rep, index[row / ROW_INDEX_STEP], row % ROW_INDEX_STEP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_indexes_and_leaf_offsets_are_independent() {
        let rows = 600;
        let rep: Vec<_> = [0, 1].into_iter().cycle().take(2 * rows).collect();
        let offsets = ListOffsets::I32(IrBuf::from_vec(
            (0..=rows).map(|row| 10 + 2 * row as i32).collect(),
        ));
        let levels = Levels::try_new(
            vec![1; rep.len()],
            Some(Arc::new(rep)),
            1,
            1,
            rows,
            vec![Layer::List(Arc::new(offsets))],
            10,
        )
        .unwrap();
        for row in 0..=rows {
            assert_eq!(levels.level(row), 2 * row);
            assert_eq!(levels.slot(row), 2 * row);
        }
        assert_eq!(levels.last_row_at(0, rows, 631), 315);
    }

    #[test]
    fn unchecked_levels_preserve_row_and_slot_mapping() {
        // SAFETY: levels, row starts, and monotone list offsets satisfy `Levels::try_new`.
        let levels = unsafe {
            Levels::new_unchecked(
                vec![0, 2, 2, 2],
                Some(Arc::new(vec![0, 0, 1, 0])),
                2,
                1,
                3,
                vec![Layer::List(Arc::new(ListOffsets::I32(IrBuf::from_vec(
                    vec![2, 2, 4, 5],
                ))))],
                2,
            )
        };
        assert_eq!(
            (0..=3).map(|row| levels.level(row)).collect::<Vec<_>>(),
            [0, 1, 3, 4]
        );
        assert_eq!(
            (0..=3).map(|row| levels.slot(row)).collect::<Vec<_>>(),
            [0, 0, 2, 3]
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "valid planner levels and slot mapping")]
    fn debug_unchecked_levels_still_check_offsets() {
        let offsets = Layer::List(Arc::new(ListOffsets::I32(IrBuf::from_vec(vec![0, 2, 1]))));
        // SAFETY: intentionally malformed under debug assertions to verify the debug check fires.
        let _ = unsafe { Levels::new_unchecked(vec![1; 2], None, 1, 0, 2, vec![offsets], 0) };
    }

    #[test]
    fn malformed_levels_and_offsets_are_rejected() {
        let offsets = Layer::List(Arc::new(ListOffsets::I32(IrBuf::from_vec(vec![0, 2, 1]))));
        assert!(Levels::try_new(vec![1; 2], None, 1, 0, 2, vec![offsets], 0).is_err());
        assert!(
            Levels::try_new(vec![1; 2], Some(Arc::new(vec![1, 0])), 1, 1, 1, vec![], 0).is_err()
        );
    }
}
