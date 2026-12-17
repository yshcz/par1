//! Pages of nested columns, which end only between top-level rows.
//!
//! The rows of a leaf are planned from its levels: a page ends at the first
//! row start where its rows, levels or estimated bytes reach their limits
//! (see [`plan`]). The planned rows are offered to the value encoder as
//! the leaf slots they cover. If the value encoder takes fewer, ending its
//! page early (dictionary keys, PLAIN byte arrays, dictionary checks), the
//! page ends at the row it stopped in, which it is made to take in full.
//! Rows without slots (null and empty lists) join the page they follow,
//! whatever the batches, so that pages end at the same rows however the
//! rows are split into batches.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;

use crate::leaf::LeafColumnData;

use crate::levels::Levels;
use par1_kernel::levels::{PageBudget, Planned, level_bit_width, plan, skip_rows};

use super::values::{Decision, Step, page_row_limit};
use super::{ColumnEncoder, LevelSpan, PageStream, Segment};
use crate::options::WriteOptions;

/// The levels and page limits of a nested column.
#[derive(Debug, Clone, Copy)]
pub(super) struct NestedConfig {
    pub(super) max_def: u8,
    pub(super) max_rep: u8,
    /// Bits of the definition and repetition level of each level.
    pub(super) level_bits: u64,
    row_limit: usize,
    page_bits: u64,
}

impl NestedConfig {
    /// The configuration of `descr`, if it is nested: it has repetition
    /// levels or definition levels above 1.
    pub(super) fn new(descr: &ColumnDescriptor, props: &WriteOptions) -> Option<Self> {
        let (max_def, max_rep) = (descr.max_def_level(), descr.max_rep_level());

        if max_rep == 0 && max_def <= 1 {
            return None;
        }

        // `check_supported` bounds the levels
        let (max_def, max_rep) = (max_def as u8, max_rep as u8);
        let path = descr.path();

        Some(Self {
            max_def,
            max_rep,
            level_bits: u64::from(level_bit_width(max_def) + level_bit_width(max_rep)),
            row_limit: page_row_limit(props, path),
            page_bits: (props.column_data_page_bytes(path) as u64).saturating_mul(8),
        })
    }
}

/// A plan of rows `row..end_row` at levels `level..end_level`.
#[derive(Debug, Clone, Copy)]
struct RowPlan {
    end_row: usize,
    end_level: usize,
    /// Whether the page is full at `end_row`.
    full: bool,
}

impl ColumnEncoder {
    /// Writes the rows `row..end` of the nested leaf `array` with `levels`;
    /// row `row` starts at level `level`.
    pub(super) fn write_nested(
        &mut self,
        array: &Arc<LeafColumnData>,
        levels: &Arc<Levels>,
        mut row: usize,
        end: usize,
        mut level: usize,
        mut stream: Option<&mut PageStream<'_>>,
    ) -> Result<()> {
        let Some(config) = self.nested else {
            return Err(ParquetError::general_fmt(format_args!(
                "nested leaf for the flat column '{}'",
                self.descr.path()
            )));
        };

        let end_level = levels.level(end);
        let mut plan: Option<RowPlan> = None;
        while row < end {
            let p = match plan {
                Some(p) if p.end_row > row => p,
                _ => {
                    let p = self.plan_rows(&config, levels, row, level, end, end_level);
                    plan = Some(p);
                    p
                }
            };

            let slot = levels.slot(row);
            let target = levels.slot(p.end_row);

            // Rows without slots join the page
            let blank = levels.last_row_at(row, p.end_row, slot);

            if blank > row {
                let blank_level = self.level_after(levels, row, level, blank, &p);
                self.take(array, levels, row..blank, level..blank_level, slot..slot, 0);
                (row, level) = (blank, blank_level);

                if row == p.end_row {
                    if p.full {
                        self.flush_page(stream.as_deref_mut())?;
                    }
                    plan = None;
                }

                continue;
            }

            match self
                .values
                .step(array.as_ref(), slot, target - slot, false)?
            {
                Step::Took {
                    rows: n,
                    values: mut valid,
                } => {
                    let mut stop = slot + n;
                    let mut r = p.end_row;

                    if stop < target {
                        r = levels.last_row_at(row, p.end_row, stop);

                        if levels.slot(r) < stop {
                            // The rest of the row
                            let next = levels.slot(r + 1);

                            match self.values.step(array.as_ref(), stop, next - stop, true)? {
                                Step::Took { rows: m, values } if m == next - stop => {
                                    valid += values;
                                }
                                s => {
                                    return Err(ParquetError::general_fmt(format_args!(
                                        "value encoder did not take a whole row: {s:?}"
                                    )));
                                }
                            }

                            (r, stop) = (r + 1, next);
                        }
                    }

                    let r_level = self.level_after(levels, row, level, r, &p);
                    self.take(array, levels, row..r, level..r_level, slot..stop, valid);
                    (row, level) = (r, r_level);

                    if self.values.check_due()
                        && self.check_dictionary(stream.as_deref_mut())? != Decision::Keep
                    {
                        plan = None;
                        continue;
                    }

                    if row == p.end_row {
                        if p.full {
                            self.flush_page(stream.as_deref_mut())?;
                        }
                        plan = None;
                    }
                }
                Step::FlushPage => {
                    self.flush_page(stream.as_deref_mut())?;
                    plan = None;
                }
                Step::Check => {
                    if self.check_dictionary(stream.as_deref_mut())? != Decision::Keep {
                        plan = None;
                    }
                }
            }
        }

        Ok(())
    }

    /// The level where row `to` starts, for rows `row..=to` of plan `p` of
    /// rows starting at level `level`.
    fn level_after(
        &self,
        levels: &Levels,
        row: usize,
        level: usize,
        to: usize,
        p: &RowPlan,
    ) -> usize {
        if to == p.end_row {
            return p.end_level;
        }

        match levels.rep() {
            None => level + (to - row),
            Some(rep) => skip_rows(rep, level, to - row),
        }
    }

    /// Plans the rows from `row`, at `level`, to at most `end`, at
    /// `end_level`, within the limits of the open page.
    fn plan_rows(
        &self,
        config: &NestedConfig,
        levels: &Levels,
        row: usize,
        level: usize,
        end: usize,
        end_level: usize,
    ) -> RowPlan {
        let page = &self.page;
        let value_bits = self.values.plain_value_bits();
        let spent = page.levels as u64 * config.level_bits + page.values() as u64 * value_bits;
        let budget = PageBudget {
            rows: config.row_limit.saturating_sub(page.rows),
            levels: self.values.page_rows().saturating_sub(page.levels),
            bits: config.page_bits.saturating_sub(spent),
            level_bits: config.level_bits,
            value_bits,
        };

        let Planned {
            rows,
            levels: n,
            full,
            ..
        } = plan(
            &levels.def,
            levels.rep(),
            levels.max_def,
            level,
            end_level,
            &budget,
        );

        debug_assert!(rows <= end - row);

        RowPlan {
            end_row: row + rows,
            end_level: level + n,
            full,
        }
    }

    /// Adds the rows `rows` of the nested leaf `array`, at `level_range` and
    /// the leaf slots `slots`, `written` of which are valid, to the open page.
    fn take(
        &mut self,
        array: &Arc<LeafColumnData>,
        levels: &Arc<Levels>,
        rows: std::ops::Range<usize>,
        level_range: std::ops::Range<usize>,
        slots: std::ops::Range<usize>,
        written: usize,
    ) {
        let len = slots.len();
        debug_assert!(written <= len, "more values than slots");
        debug_assert!(written <= level_range.len(), "nulls would wrap");

        if len > 0 {
            self.page.segments.push(Segment {
                array: Arc::clone(array),
                offset: slots.start,
                len,
                nulls: len - written,
            });
        }

        let page = &mut self.page;
        page.rows += rows.len();
        page.levels += level_range.len();
        page.nulls += level_range.len() - written;

        match page.spans.last_mut() {
            Some(s) if Arc::ptr_eq(&s.levels, levels) && s.level_range.end == level_range.start => {
                s.rows.end = rows.end;
                s.level_range.end = level_range.end;
            }
            _ => page.spans.push(LevelSpan {
                array: Arc::clone(array),
                levels: Arc::clone(levels),
                rows,
                level_range,
            }),
        }
    }
}
