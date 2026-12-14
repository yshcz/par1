//! The error of `par1_format::errors` and that of `parquet::errors`.
//!
//! The variants map to each other with their message:
//! `General`, `NYI`, `EOF`, `InvalidInput` (`ArrowError` in `parquet`) and
//! `External` (the boxed error moves, it is not re-wrapped). The variants
//! without a counterpart on the other side map to the closest one:
//!
//! | native                       | `parquet`                                |
//! |------------------------------|------------------------------------------|
//! | `Io(e)`                      | `External(Box::new(e))`                  |
//! | `ChecksumMismatch { .. }`    | `General` with the native text           |
//! | a variant added later        | `General` with the native text           |
//!
//! | `parquet`                    | native                                   |
//! |------------------------------|------------------------------------------|
//! | `External` of an `io::Error` | `Io(e)` (how `parquet` holds I/O errors) |
//! | `IndexOutOfBound(i, n)`      | `General("Index {i} out of bound: {n}")` |
//! | `NeedMoreData(n)`            | `EOF("NeedMoreData: {n}")`               |
//! | `NeedMoreDataRange(a..b)`    | `EOF("NeedMoreDataRange: {a}..{b}")`     |
//! | a variant added later        | `External(Box::new(e))`                  |
//!
//! So an `Io` error comes back as it was, and so does a native `External`
//! that does not hold an `io::Error`. [`error_to_parquet`] unwraps an
//! `External` that holds a `parquet` error, so the last row comes back as it
//! was too.

use par1_format::errors::{ParquetError, ParquetErrorKind};
use parquet::errors as pq;

/// Converts a native error to `parquet`'s, keeping the variant and message.
pub fn error_to_parquet(e: ParquetError) -> pq::ParquetError {
    match e.kind() {
        ParquetErrorKind::General(_)
        | ParquetErrorKind::NYI(_)
        | ParquetErrorKind::EOF(_)
        | ParquetErrorKind::InvalidInput(_)
        | ParquetErrorKind::Io(_)
        | ParquetErrorKind::External(_) => match e.into_kind() {
            ParquetErrorKind::General(m) => pq::ParquetError::General(m.into_owned()),
            ParquetErrorKind::NYI(m) => pq::ParquetError::NYI(m.into_owned()),
            ParquetErrorKind::EOF(m) => pq::ParquetError::EOF(m.into_owned()),
            ParquetErrorKind::InvalidInput(m) => pq::ParquetError::ArrowError(m.into_owned()),
            ParquetErrorKind::Io(e) => pq::ParquetError::External(Box::new(e)),
            ParquetErrorKind::External(e) => match e.downcast::<pq::ParquetError>() {
                Ok(e) => *e,
                Err(e) => pq::ParquetError::External(e),
            },
            _ => unreachable!(),
        },
        _ => pq::ParquetError::General(e.to_string()),
    }
}

/// Converts a `parquet` error to the native one, keeping the variant and
/// message, or mapping to the closest variant (see the [module](self)).
pub fn error_from_parquet(e: pq::ParquetError) -> ParquetError {
    match e {
        pq::ParquetError::General(m) => ParquetError::general(m),
        pq::ParquetError::NYI(m) => ParquetError::nyi(m),
        pq::ParquetError::EOF(m) => ParquetError::eof(m),
        pq::ParquetError::ArrowError(m) => ParquetError::invalid_input(m),
        pq::ParquetError::External(e) => match e.downcast::<std::io::Error>() {
            Ok(e) => ParquetError::io(*e),
            Err(e) => ParquetError::external(e),
        },
        e @ pq::ParquetError::IndexOutOfBound(..) => ParquetError::general(e.to_string()),
        e @ (pq::ParquetError::NeedMoreData(_) | pq::ParquetError::NeedMoreDataRange(_)) => {
            ParquetError::eof(e.to_string())
        }
        other => ParquetError::external(Box::new(other)),
    }
}
