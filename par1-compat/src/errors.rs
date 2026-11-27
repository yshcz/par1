//! The error of `par1_format::errors` and that of `parquet::errors`.
//!
//! The variants map to each other with their message:
//! `General`, `NYI`, `EOF`, `InvalidInput` (`ArrowError` in `parquet`) and
//! `External` (the boxed error moves, it is not re-wrapped). The `parquet`
//! variants without a native counterpart map to the closest one, with
//! `parquet`'s text as the message:
//!
//! | `parquet`                  | native                                   |
//! |----------------------------|------------------------------------------|
//! | `IndexOutOfBound(i, n)`    | `General("Index {i} out of bound: {n}")` |
//! | `NeedMoreData(n)`          | `EOF("NeedMoreData: {n}")`               |
//! | `NeedMoreDataRange(a..b)`  | `EOF("NeedMoreDataRange: {a}..{b}")`     |
//! | a variant added later      | `External(Box::new(e))`                  |
//!
//! [`error_to_parquet`] unwraps an `External` that holds a `parquet` error,
//! so the last row comes back as it was. A native variant added later maps
//! to `General` with the native text.

use par1_format::errors::ParquetError;
use parquet::errors as pq;

/// Converts a native error to `parquet`'s, keeping the variant and message.
pub fn error_to_parquet(e: ParquetError) -> pq::ParquetError {
    match e {
        ParquetError::General(m) => pq::ParquetError::General(m),
        ParquetError::NYI(m) => pq::ParquetError::NYI(m),
        ParquetError::EOF(m) => pq::ParquetError::EOF(m),
        ParquetError::InvalidInput(m) => pq::ParquetError::ArrowError(m),
        ParquetError::External(e) => match e.downcast::<pq::ParquetError>() {
            Ok(e) => *e,
            Err(e) => pq::ParquetError::External(e),
        },
        other => pq::ParquetError::General(other.to_string()),
    }
}

/// Converts a `parquet` error to the native one, keeping the variant and
/// message, or mapping to the closest variant (see the [module](self)).
pub fn error_from_parquet(e: pq::ParquetError) -> ParquetError {
    match e {
        pq::ParquetError::General(m) => ParquetError::General(m),
        pq::ParquetError::NYI(m) => ParquetError::NYI(m),
        pq::ParquetError::EOF(m) => ParquetError::EOF(m),
        pq::ParquetError::ArrowError(m) => ParquetError::InvalidInput(m),
        pq::ParquetError::External(e) => ParquetError::External(e),
        e @ pq::ParquetError::IndexOutOfBound(..) => ParquetError::General(e.to_string()),
        e @ (pq::ParquetError::NeedMoreData(_) | pq::ParquetError::NeedMoreDataRange(_)) => {
            ParquetError::EOF(e.to_string())
        }
        other => ParquetError::External(Box::new(other)),
    }
}
