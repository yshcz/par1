//! Depth limits for Arrow type trees.

use arrow_schema::DataType as A;
use par1_format::errors::{ParquetError, Result};

// A mapped Parquet group can contribute both a list/map and a struct
// field. Leave room for both while bounding caller-defined type trees.
pub(crate) const MAX_TYPE_DEPTH: usize = 2 * super::MAX_NESTING_DEPTH + 2;

pub(crate) fn next_depth(remaining: usize) -> Result<usize> {
    remaining.checked_sub(1).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "Schema types are nested deeper than {MAX_TYPE_DEPTH}"
        ))
    })
}

/// Checks depth before handing Arrow types to a recursive conversion.
pub(crate) fn check_depth<'a>(types: impl IntoIterator<Item = &'a A>) -> Result<()> {
    let mut pending = Vec::new();
    for root in types {
        pending.push((root, MAX_TYPE_DEPTH));
        while let Some((data, remaining)) = pending.pop() {
            let remaining = next_depth(remaining)?;
            match data {
                A::List(field)
                | A::ListView(field)
                | A::LargeList(field)
                | A::LargeListView(field)
                | A::FixedSizeList(field, _)
                | A::Map(field, _) => pending.push((field.data_type(), remaining)),
                A::Struct(fields) => {
                    pending.extend(fields.iter().map(|f| (f.data_type(), remaining)));
                }
                A::Union(fields, _) => {
                    pending.extend(fields.iter().map(|(_, f)| (f.data_type(), remaining)));
                }
                A::Dictionary(keys, values) => {
                    pending.push((keys, remaining));
                    pending.push((values, remaining));
                }
                A::RunEndEncoded(ends, values) => {
                    pending.push((ends.data_type(), remaining));
                    pending.push((values.data_type(), remaining));
                }
                _ => {}
            }
        }
    }
    Ok(())
}
