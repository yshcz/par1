//! Error translation between [`par1_format::errors::ParquetError`] and
//! [`datafusion_common::DataFusionError`].

use arrow_schema::ArrowError;
use datafusion_common::DataFusionError;
use par1_format::errors::{ParquetError, ParquetErrorKind};

/// Translates a [`ParquetError`] into a [`DataFusionError`].
///
/// Preserves structured error categories where possible:
/// - [`ParquetErrorKind::NYI`] becomes [`DataFusionError::NotImplemented`].
/// - [`ParquetErrorKind::Io`] unwraps inner [`object_store::Error`] values into
///   [`DataFusionError::ObjectStore`] and maps other I/O errors into
///   [`DataFusionError::IoError`].
/// - [`ParquetErrorKind::External`] unwraps nested [`DataFusionError`],
///   [`ArrowError`], or [`object_store::Error`] values without double-wrapping.
/// - Format, EOF, checksum, and invalid-input errors are preserved as
///   [`DataFusionError::External`] wrapping the original [`ParquetError`].
#[must_use]
pub(crate) fn par1_to_df_error(err: ParquetError) -> DataFusionError {
    match err.kind() {
        ParquetErrorKind::NYI(_) => match err.into_kind() {
            ParquetErrorKind::NYI(msg) => DataFusionError::NotImplemented(msg.into_owned()),
            _ => unreachable!("checked NYI variant"),
        },
        ParquetErrorKind::Io(_) => match err.into_kind() {
            ParquetErrorKind::Io(io_err) => {
                if io_err
                    .get_ref()
                    .is_some_and(|inner| inner.is::<object_store::Error>())
                {
                    let inner = io_err
                        .into_inner()
                        .expect("verified inner error via get_ref")
                        .downcast::<object_store::Error>()
                        .expect("verified object_store::Error via is");

                    DataFusionError::ObjectStore(inner)
                } else {
                    DataFusionError::IoError(io_err)
                }
            }
            _ => unreachable!("checked Io variant"),
        },
        ParquetErrorKind::External(_) => match err.into_kind() {
            ParquetErrorKind::External(source) => {
                let source = match source.downcast::<DataFusionError>() {
                    Ok(df_err) => return *df_err,
                    Err(source) => source,
                };

                let source = match source.downcast::<ArrowError>() {
                    Ok(arrow_err) => return DataFusionError::ArrowError(arrow_err, None),
                    Err(source) => source,
                };

                let source = match source.downcast::<object_store::Error>() {
                    Ok(obj_err) => return DataFusionError::ObjectStore(obj_err),
                    Err(source) => source,
                };

                DataFusionError::External(source)
            }
            _ => unreachable!("checked External variant"),
        },
        ParquetErrorKind::General(_)
        | ParquetErrorKind::EOF(_)
        | ParquetErrorKind::InvalidInput(_)
        | ParquetErrorKind::ChecksumMismatch { .. }
        | _ => DataFusionError::External(Box::new(err)),
    }
}

/// Wraps a [`DataFusionError`] in a [`ParquetError`] for propagation through
/// `par1` filter or I/O callbacks.
///
/// Round-tripping through [`par1_to_df_error`] recovers the original
/// [`DataFusionError`] cleanly.
#[must_use]
pub(crate) fn df_to_par1_error(err: DataFusionError) -> ParquetError {
    match err {
        DataFusionError::IoError(io_err) => ParquetError::io(io_err),
        other => ParquetError::external(Box::new(other)),
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    #[test]
    fn nyi_maps_to_not_implemented() {
        let df = par1_to_df_error(ParquetError::nyi("virtual columns"));
        assert!(matches!(df, DataFusionError::NotImplemented(ref s) if s == "virtual columns"));
    }

    #[test]
    fn io_error_preserves_kind() {
        let df = par1_to_df_error(ParquetError::io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short read",
        )));

        assert!(
            matches!(df, DataFusionError::IoError(ref e) if e.kind() == io::ErrorKind::UnexpectedEof)
        );
    }

    #[test]
    fn io_wrapping_object_store_error_unwraps() {
        let obj = object_store::Error::NotFound {
            path: "missing.parquet".to_string(),
            source: Box::new(io::Error::new(io::ErrorKind::NotFound, "missing")),
        };

        let io_err = io::Error::new(io::ErrorKind::NotFound, obj);
        let df = par1_to_df_error(ParquetError::io(io_err));
        assert!(matches!(
            df,
            DataFusionError::ObjectStore(ref e)
                if matches!(e.as_ref(), object_store::Error::NotFound { path, .. } if path == "missing.parquet")
        ));
    }

    #[test]
    fn datafusion_error_roundtrips_without_double_wrapping() {
        let orig = DataFusionError::Plan("bad predicate".to_string());
        let wrapped = df_to_par1_error(orig);
        let recovered = par1_to_df_error(wrapped);
        assert!(matches!(recovered, DataFusionError::Plan(ref s) if s == "bad predicate"));
    }

    #[test]
    fn arrow_error_unwraps_from_external() {
        let wrapped = ParquetError::external(Box::new(ArrowError::InvalidArgumentError(
            "bad array".to_string(),
        )));

        let df = par1_to_df_error(wrapped);
        assert!(matches!(df, DataFusionError::ArrowError(_, None)));
    }

    #[test]
    fn general_and_checksum_preserve_parquet_error() {
        let df = par1_to_df_error(ParquetError::checksum_mismatch(128, 1, 2));
        let DataFusionError::External(source) = df else {
            panic!("expected External error");
        };

        assert!(source.downcast_ref::<ParquetError>().is_some());
        assert!(source.to_string().contains("checksum mismatch"));

        let df = par1_to_df_error(ParquetError::general("corrupt footer"));
        let DataFusionError::External(source) = df else {
            panic!("expected External error");
        };

        assert!(source.downcast_ref::<ParquetError>().is_some());
    }
}
