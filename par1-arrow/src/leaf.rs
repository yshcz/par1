use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field};
use par1_format::errors::{ParquetError, Result};

use crate::dict_input::normalize;
use crate::nested::{self, Levels};

/// The input for one Parquet leaf column.
///
/// Holds a reference to the Arrow array and, for a leaf of a nested column,
/// its definition and repetition levels; no values are copied.
#[derive(Debug, Clone)]
pub struct LeafColumn {
    /// For a nested leaf, the leaf array with the slots to write as its
    /// valid ones.
    array: ArrayRef,
    levels: Option<Arc<Levels>>,
    /// A null in a required field.
    error: Option<String>,
    /// The type of the leaf array as given, before [`normalize`].
    data_type: DataType,
}

impl LeafColumn {
    /// Splits `array`, a column of `field`, into its Parquet leaf columns, in
    /// schema order.
    ///
    /// Returns [`ParquetError::NYI`] for types this writer cannot encode yet.
    /// Nulls in a non-nullable `field`, or in a non-nullable field nested in
    /// it at a position that is written, are reported when the leaf is
    /// written.
    ///
    /// Returns an error if the type of `array` is not compatible with `field`:
    /// values must have the same logical type (as a dictionary, run-end encoded,
    /// or neither, with any offset width or view layout of strings and binaries)
    /// at every level of nesting.
    pub fn compute(field: &Field, array: &ArrayRef) -> Result<Vec<Self>> {
        if !types_compatible(field.data_type(), array.data_type()) {
            return Err(incompatible(field, array.data_type()));
        }

        if !is_nested(field.data_type()) {
            check_flat(field.data_type())?;
            return Ok(vec![Self {
                array: normalize(array)?,
                levels: None,
                error: None,
                data_type: array.data_type().clone(),
            }]);
        }

        Ok(nested::compute(field, array)?
            .into_iter()
            .map(|leaf| Self {
                array: leaf.array,
                levels: leaf.levels,
                error: leaf.error,
                data_type: leaf.data_type,
            })
            .collect())
    }

    /// The number of rows in this leaf.
    pub fn len(&self) -> usize {
        self.levels
            .as_ref()
            .map_or_else(|| self.array.len(), |l| l.rows)
    }

    /// Returns `true` if this leaf has no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The normalized leaf Arrow array.
    pub fn array(&self) -> &ArrayRef {
        &self.array
    }

    /// The definition and repetition levels for a nested leaf, or `None` for a flat leaf.
    pub fn levels(&self) -> Option<&Arc<Levels>> {
        self.levels.as_ref()
    }

    /// Deferred validation error recorded while splitting a nested column, if any.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// The original Arrow data type of the leaf array before normalization.
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }
}

/// Returns an incompatible-type error for `array` given `field`.
pub fn incompatible(field: &Field, array: &DataType) -> ParquetError {
    ParquetError::InvalidInput(format!(
        "Incompatible type. Field '{}' has type {}, array has type {array}",
        field.name(),
        logical_type(field.data_type()),
    ))
}

/// The type of the values of `data_type`, through dictionaries and run-end
/// encoding.
fn logical_type(mut data_type: &DataType) -> &DataType {
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            d => return d,
        }
    }
}

/// Whether the values of `data_type`, through dictionaries and run-end
/// encoding, may be null although its field is not: a run-end encoded field
/// with a nullable values field maps to an optional Parquet column.
pub fn encoded_values_nullable(mut data_type: &DataType) -> bool {
    let mut nullable = false;
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => {
                nullable |= values.is_nullable();
                data_type = values.data_type();
            }
            _ => return nullable,
        }
    }
}

/// Whether arrays of type `array` can be written to a field of type `field`:
/// their values have equal types, whether as dictionaries, run-end encoded or
/// neither, with any offset width or view layout of strings and of binaries;
/// containers of the same kind (and list length, and map sortedness) have
/// compatible children, whatever their names, metadata and nullability.
pub fn types_compatible(field: &DataType, array: &DataType) -> bool {
    use DataType::*;

    match (logical_type(field), logical_type(array)) {
        (Struct(f), Struct(a)) => {
            f.len() == a.len()
                && f.iter()
                    .zip(a)
                    .all(|(f, a)| types_compatible(f.data_type(), a.data_type()))
        }
        (List(f), List(a))
        | (LargeList(f), LargeList(a))
        | (ListView(f), ListView(a))
        | (LargeListView(f), LargeListView(a)) => types_compatible(f.data_type(), a.data_type()),
        (FixedSizeList(f, fl), FixedSizeList(a, al)) if fl == al => {
            types_compatible(f.data_type(), a.data_type())
        }
        (Map(f, fs), Map(a, as_)) if fs == as_ => types_compatible(f.data_type(), a.data_type()),
        (Utf8 | Utf8View | LargeUtf8, Utf8 | Utf8View | LargeUtf8)
        | (Binary | BinaryView | LargeBinary, Binary | BinaryView | LargeBinary) => true,
        (f, a) => f.equals_datatype(a),
    }
}

/// Whether `data_type` is one of the nested types this writer encodes.
pub fn is_nested(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Struct(_)
            | DataType::List(_)
            | DataType::LargeList(_)
            | DataType::ListView(_)
            | DataType::LargeListView(_)
            | DataType::FixedSizeList(..)
            | DataType::Map(..)
    )
}

/// Returns an error unless `data_type` is a non-nested type, or a
/// dictionary or run-end encoded array of one, through any layers of them.
pub fn check_flat(data_type: &DataType) -> Result<()> {
    if logical_type(data_type).is_nested() {
        return Err(ParquetError::NYI(format!(
            "par1 cannot write {data_type} columns yet"
        )));
    }

    Ok(())
}

/// Returns an error unless every type within `data_type` is supported:
/// the nested types of [`is_nested`] with leaves of non-nested types.
pub fn check_type(data_type: &DataType) -> Result<()> {
    match data_type {
        DataType::Struct(fields) => fields.iter().try_for_each(|f| check_type(f.data_type())),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => check_type(f.data_type()),
        d => check_flat(d),
    }
}

/// The leaf fields of `field`, in schema order.
pub fn leaf_fields(field: &Field) -> Vec<&Field> {
    fn visit<'a>(field: &'a Field, out: &mut Vec<&'a Field>) {
        match field.data_type() {
            DataType::Struct(fields) => fields.iter().for_each(|f| visit(f, out)),
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _) => visit(f, out),
            _ => out.push(field),
        }
    }

    let mut out = vec![];
    visit(field, &mut out);
    out
}
