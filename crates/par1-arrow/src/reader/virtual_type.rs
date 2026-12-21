//! Arrow [`ExtensionType`] definitions for Parquet virtual columns.
//!
//! Virtual columns represent values synthesized by the reader from file and
//! row-group metadata rather than stored in Parquet column chunks. These
//! extension types follow the `parquet.virtual.*` metadata convention shared
//! with `arrow-rs` and DataFusion:
//!
//! - [`RowNumber`] (`parquet.virtual.row_number`, storage type [`DataType::Int64`])
//! - [`RowGroupIndex`] (`parquet.virtual.row_group_index`, storage type [`DataType::Int64`])
//!
//! Both types store an empty string (`""`) in `ARROW:extension:metadata`.
//! Annotate fields with [`Field::with_extension_type`] or
//! [`Field::try_with_extension_type`], detect the `parquet.virtual.` prefix
//! with [`is_virtual_column`], validate the full extension contract with
//! [`Field::try_extension_type`], and convert a tagged
//! [`FieldRef`](arrow_schema::FieldRef) into a [`VirtualColumn`](super::VirtualColumn)
//! via `VirtualColumn::try_from(&field_ref)`.
//!
//! # Example
//!
//! ```
//! use arrow_schema::{DataType, Field};
//! use par1_arrow::reader::{RowGroupIndex, RowNumber, is_virtual_column};
//!
//! let row_num = Field::new("row_number", DataType::Int64, false).with_extension_type(RowNumber);
//! let rg_idx =
//!     Field::new("row_group_index", DataType::Int64, false).with_extension_type(RowGroupIndex);
//!
//! assert!(is_virtual_column(&row_num));
//! assert!(is_virtual_column(&rg_idx));
//! assert_eq!(row_num.try_extension_type::<RowNumber>().unwrap(), RowNumber);
//! assert_eq!(
//!     rg_idx.try_extension_type::<RowGroupIndex>().unwrap(),
//!     RowGroupIndex
//! );
//! ```

use arrow_schema::extension::ExtensionType;
use arrow_schema::{ArrowError, DataType, Field};

/// Prefix shared by Parquet virtual column extension type names.
const VIRTUAL_PREFIX: &str = "parquet.virtual.";

fn deserialize_virtual_metadata(
    metadata: Option<&str>,
) -> std::result::Result<&'static str, ArrowError> {
    if metadata.is_some_and(str::is_empty) {
        Ok("")
    } else {
        Err(ArrowError::InvalidArgumentError(
            "Virtual column extension type expects an empty string as metadata".to_owned(),
        ))
    }
}

fn supports_virtual_data_type(data_type: &DataType) -> std::result::Result<(), ArrowError> {
    match data_type {
        DataType::Int64 => Ok(()),
        data_type => Err(ArrowError::InvalidArgumentError(format!(
            "Virtual column data type mismatch, expected Int64, found {data_type}"
        ))),
    }
}

/// Arrow [`ExtensionType`] for file-global row numbers.
///
/// Extension name: `parquet.virtual.row_number`.
///
/// This virtual column has storage type [`DataType::Int64`] and requires
/// empty-string (`""`) extension metadata.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowNumber;

impl ExtensionType for RowNumber {
    const NAME: &'static str = "parquet.virtual.row_number";
    type Metadata = &'static str;

    fn metadata(&self) -> &Self::Metadata {
        &""
    }

    fn serialize_metadata(&self) -> Option<String> {
        Some(String::new())
    }

    fn deserialize_metadata(
        metadata: Option<&str>,
    ) -> std::result::Result<Self::Metadata, ArrowError> {
        deserialize_virtual_metadata(metadata)
    }

    fn supports_data_type(&self, data_type: &DataType) -> std::result::Result<(), ArrowError> {
        supports_virtual_data_type(data_type)
    }

    fn try_new(
        data_type: &DataType,
        _metadata: Self::Metadata,
    ) -> std::result::Result<Self, ArrowError> {
        Self.supports_data_type(data_type).map(|()| Self)
    }

    fn validate(
        data_type: &DataType,
        _metadata: Self::Metadata,
    ) -> std::result::Result<(), ArrowError> {
        Self.supports_data_type(data_type)
    }
}

/// Arrow [`ExtensionType`] for file-global row group indices.
///
/// Extension name: `parquet.virtual.row_group_index`.
///
/// This virtual column has storage type [`DataType::Int64`] and requires
/// empty-string (`""`) extension metadata.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowGroupIndex;

impl ExtensionType for RowGroupIndex {
    const NAME: &'static str = "parquet.virtual.row_group_index";
    type Metadata = &'static str;

    fn metadata(&self) -> &Self::Metadata {
        &""
    }

    fn serialize_metadata(&self) -> Option<String> {
        Some(String::new())
    }

    fn deserialize_metadata(
        metadata: Option<&str>,
    ) -> std::result::Result<Self::Metadata, ArrowError> {
        deserialize_virtual_metadata(metadata)
    }

    fn supports_data_type(&self, data_type: &DataType) -> std::result::Result<(), ArrowError> {
        supports_virtual_data_type(data_type)
    }

    fn try_new(
        data_type: &DataType,
        _metadata: Self::Metadata,
    ) -> std::result::Result<Self, ArrowError> {
        Self.supports_data_type(data_type).map(|()| Self)
    }

    fn validate(
        data_type: &DataType,
        _metadata: Self::Metadata,
    ) -> std::result::Result<(), ArrowError> {
        Self.supports_data_type(data_type)
    }
}

/// Returns `true` if `field` carries a `parquet.virtual.*` Arrow extension
/// type name.
///
/// This inspects only the `ARROW:extension:name` prefix, matching `arrow-rs`;
/// call [`Field::try_extension_type`] with [`RowNumber`] or [`RowGroupIndex`]
/// to validate storage type and extension metadata.
pub fn is_virtual_column(field: &Field) -> bool {
    field
        .extension_type_name()
        .is_some_and(|name| name.starts_with(VIRTUAL_PREFIX))
}

mod parse {
    use arrow_schema::Field;
    use arrow_schema::extension::{EXTENSION_TYPE_NAME_KEY, ExtensionType};
    use par1_format::errors::{ParquetError, Result};

    use crate::reader::virtual_type::{RowGroupIndex, RowNumber};

    /// Validated kind of a `parquet.virtual.*` Arrow field.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum ParsedVirtualColumn {
        RowNumber,
        RowGroupIndex,
    }

    /// Validates and parses an Arrow [`Field`] tagged with a `parquet.virtual.*`
    /// extension type.
    ///
    /// Validates both `ARROW:extension:name` and the full [`ExtensionType`]
    /// contract ([`arrow_schema::DataType::Int64`] storage type and empty-string
    /// `ARROW:extension:metadata`), failing with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// on missing metadata, non-empty metadata, wrong storage type, or an unknown
    /// extension name.
    pub(crate) fn parse_virtual_column_field(field: &Field) -> Result<ParsedVirtualColumn> {
        let Some(name) = field.extension_type_name() else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Virtual column field {:?} is missing extension type metadata '{EXTENSION_TYPE_NAME_KEY}'",
                field.name(),
            )));
        };
        match name {
            RowNumber::NAME => {
                field.try_extension_type::<RowNumber>().map_err(|err| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Invalid virtual column field {:?} for extension type '{}': {err}",
                        field.name(),
                        RowNumber::NAME,
                    ))
                })?;
                Ok(ParsedVirtualColumn::RowNumber)
            }
            RowGroupIndex::NAME => {
                field.try_extension_type::<RowGroupIndex>().map_err(|err| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Invalid virtual column field {:?} for extension type '{}': {err}",
                        field.name(),
                        RowGroupIndex::NAME,
                    ))
                })?;
                Ok(ParsedVirtualColumn::RowGroupIndex)
            }
            other => Err(ParquetError::invalid_input_fmt(format_args!(
                "Unsupported virtual column extension type {other:?} on field {:?} (expected '{}' or '{}')",
                field.name(),
                RowNumber::NAME,
                RowGroupIndex::NAME,
            ))),
        }
    }
}

pub(crate) use parse::{ParsedVirtualColumn, parse_virtual_column_field};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::FieldRef;
    use arrow_schema::extension::{EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY};
    use par1_format::errors::{ParquetError, ParquetErrorKind};
    use parquet::arrow as arrow_rs;

    use super::*;

    fn assert_invalid_input(err: ParquetError, needle: &str) {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "expected error containing {needle:?}, got {msg:?}"
        );
    }

    #[test]
    fn row_number_extension_type_contract() {
        assert_eq!(RowNumber::NAME, "parquet.virtual.row_number");
        assert_eq!(RowNumber::NAME, arrow_rs::RowNumber::NAME);
        assert_eq!(*RowNumber.metadata(), "");
        assert_eq!(RowNumber.serialize_metadata(), Some(String::new()));
        assert_eq!(RowNumber::deserialize_metadata(Some("")).unwrap(), "");
        assert!(RowNumber::deserialize_metadata(None).is_err());
        assert!(RowNumber::deserialize_metadata(Some(" ")).is_err());
        assert!(RowNumber::deserialize_metadata(Some("{}")).is_err());
        assert!(RowNumber::validate(&DataType::Int64, "").is_ok());
        assert!(RowNumber::validate(&DataType::Int32, "").is_err());
        assert!(RowNumber::validate(&DataType::UInt64, "").is_err());

        for nullable in [false, true] {
            let mut field = Field::new("_row_number", DataType::Int64, nullable);
            field.try_with_extension_type(RowNumber).unwrap();
            assert_eq!(field.extension_type_name(), Some(RowNumber::NAME));
            assert_eq!(field.extension_type_metadata(), Some(""));
            assert_eq!(field.try_extension_type::<RowNumber>().unwrap(), RowNumber);
            assert!(is_virtual_column(&field));

            // Cross-check compatibility with arrow-rs extension type.
            assert!(arrow_rs::is_virtual_column(&field));
            assert_eq!(
                field.try_extension_type::<arrow_rs::RowNumber>().unwrap(),
                arrow_rs::RowNumber
            );
        }

        let built = Field::new("rn", DataType::Int64, false).with_extension_type(RowNumber);
        assert_eq!(built.extension_type::<RowNumber>(), RowNumber);

        // Field created with arrow-rs parses identically with par1-arrow.
        let from_arrow_rs =
            Field::new("rn", DataType::Int64, false).with_extension_type(arrow_rs::RowNumber);
        assert!(is_virtual_column(&from_arrow_rs));
        assert_eq!(
            from_arrow_rs.try_extension_type::<RowNumber>().unwrap(),
            RowNumber
        );
        assert_eq!(
            parse_virtual_column_field(&from_arrow_rs).unwrap(),
            ParsedVirtualColumn::RowNumber
        );
    }

    #[test]
    fn row_group_index_extension_type_contract() {
        assert_eq!(RowGroupIndex::NAME, "parquet.virtual.row_group_index");
        assert_eq!(RowGroupIndex::NAME, arrow_rs::RowGroupIndex::NAME);
        assert_eq!(*RowGroupIndex.metadata(), "");
        assert_eq!(RowGroupIndex.serialize_metadata(), Some(String::new()));
        assert_eq!(RowGroupIndex::deserialize_metadata(Some("")).unwrap(), "");
        assert!(RowGroupIndex::deserialize_metadata(None).is_err());
        assert!(RowGroupIndex::deserialize_metadata(Some("non-empty")).is_err());
        assert!(RowGroupIndex::validate(&DataType::Int64, "").is_ok());
        assert!(RowGroupIndex::validate(&DataType::Int32, "").is_err());
        assert!(RowGroupIndex::validate(&DataType::UInt64, "").is_err());

        for nullable in [false, true] {
            let mut field = Field::new("_rg_idx", DataType::Int64, nullable);
            field.try_with_extension_type(RowGroupIndex).unwrap();
            assert_eq!(field.extension_type_name(), Some(RowGroupIndex::NAME));
            assert_eq!(field.extension_type_metadata(), Some(""));
            assert_eq!(
                field.try_extension_type::<RowGroupIndex>().unwrap(),
                RowGroupIndex
            );
            assert!(is_virtual_column(&field));

            // Cross-check compatibility with arrow-rs extension type.
            assert!(arrow_rs::is_virtual_column(&field));
            assert_eq!(
                field
                    .try_extension_type::<arrow_rs::RowGroupIndex>()
                    .unwrap(),
                arrow_rs::RowGroupIndex
            );
        }

        let built = Field::new("rg", DataType::Int64, false).with_extension_type(RowGroupIndex);
        assert_eq!(built.extension_type::<RowGroupIndex>(), RowGroupIndex);

        let from_arrow_rs =
            Field::new("rg", DataType::Int64, true).with_extension_type(arrow_rs::RowGroupIndex);
        assert!(is_virtual_column(&from_arrow_rs));
        assert_eq!(
            from_arrow_rs.try_extension_type::<RowGroupIndex>().unwrap(),
            RowGroupIndex
        );
        assert_eq!(
            parse_virtual_column_field(&from_arrow_rs).unwrap(),
            ParsedVirtualColumn::RowGroupIndex
        );
    }

    #[test]
    fn extension_types_reject_invalid_storage_types_and_metadata() {
        for bad_type in [
            DataType::Int32,
            DataType::UInt64,
            DataType::UInt32,
            DataType::Utf8,
            DataType::Float64,
        ] {
            let mut rn = Field::new("rn", bad_type.clone(), false);
            let err = rn.try_with_extension_type(RowNumber).unwrap_err();
            assert!(err.to_string().contains("expected Int64"), "{err}");

            let mut rg = Field::new("rg", bad_type, false);
            let err = rg.try_with_extension_type(RowGroupIndex).unwrap_err();
            assert!(err.to_string().contains("expected Int64"), "{err}");
        }

        // Missing name
        let no_name = Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([(
            EXTENSION_TYPE_METADATA_KEY.to_owned(),
            String::new(),
        )]));
        assert!(
            no_name
                .try_extension_type::<RowNumber>()
                .unwrap_err()
                .to_string()
                .contains("Extension type name missing")
        );
        assert!(
            no_name
                .try_extension_type::<RowGroupIndex>()
                .unwrap_err()
                .to_string()
                .contains("Extension type name missing")
        );

        // Missing metadata key
        for name in [RowNumber::NAME, RowGroupIndex::NAME] {
            let missing_meta = Field::new("v", DataType::Int64, false).with_metadata(
                HashMap::from([(EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned())]),
            );
            if name == RowNumber::NAME {
                let err = missing_meta.try_extension_type::<RowNumber>().unwrap_err();
                assert!(
                    err.to_string()
                        .contains("expects an empty string as metadata"),
                    "{err}"
                );
            } else {
                let err = missing_meta
                    .try_extension_type::<RowGroupIndex>()
                    .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("expects an empty string as metadata"),
                    "{err}"
                );
            }

            // Non-empty metadata value
            let bad_meta = Field::new("v", DataType::Int64, false).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
                (EXTENSION_TYPE_METADATA_KEY.to_owned(), "extra".to_owned()),
            ]));
            if name == RowNumber::NAME {
                let err = bad_meta.try_extension_type::<RowNumber>().unwrap_err();
                assert!(
                    err.to_string()
                        .contains("expects an empty string as metadata"),
                    "{err}"
                );
            } else {
                let err = bad_meta.try_extension_type::<RowGroupIndex>().unwrap_err();
                assert!(
                    err.to_string()
                        .contains("expects an empty string as metadata"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn is_virtual_column_checks_prefix_case_sensitively() {
        let plain = Field::new("id", DataType::Int64, false);
        assert!(!is_virtual_column(&plain));

        let other_ext =
            Field::new("id", DataType::FixedSizeBinary(16), false).with_metadata(HashMap::from([
                (EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned()),
            ]));
        assert!(!is_virtual_column(&other_ext));

        let wrong_prefix = Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "arrow.virtual.row_number".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]));
        assert!(!is_virtual_column(&wrong_prefix));

        let wrong_case = Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "PARQUET.VIRTUAL.row_number".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]));
        assert!(!is_virtual_column(&wrong_case));

        let future_virtual =
            Field::new("path", DataType::Utf8, false).with_metadata(HashMap::from([(
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "parquet.virtual.file_name".to_owned(),
            )]));
        assert!(is_virtual_column(&future_virtual));
        assert!(arrow_rs::is_virtual_column(&future_virtual));
    }

    #[test]
    fn parse_virtual_column_field_validates_strictly_and_preserves_extra_metadata() {
        // Valid fields (including extra metadata like PARQUET:field_id and nullable=true)
        let mut rn_field = Field::new("_pos", DataType::Int64, true).with_metadata(HashMap::from(
            [("PARQUET:field_id".to_owned(), "2147483540".to_owned())],
        ));
        rn_field.try_with_extension_type(RowNumber).unwrap();
        let rn_ref: FieldRef = Arc::new(rn_field);
        assert_eq!(
            parse_virtual_column_field(&rn_ref).unwrap(),
            ParsedVirtualColumn::RowNumber
        );

        let rg_ref: FieldRef =
            Arc::new(Field::new("_rg", DataType::Int64, false).with_extension_type(RowGroupIndex));
        assert_eq!(
            parse_virtual_column_field(&rg_ref).unwrap(),
            ParsedVirtualColumn::RowGroupIndex
        );

        // Missing extension type name
        let no_ext = Field::new("rn", DataType::Int64, false);
        assert_invalid_input(
            parse_virtual_column_field(&no_ext).unwrap_err(),
            EXTENSION_TYPE_NAME_KEY,
        );

        // Unknown virtual extension type name
        let unknown_virtual =
            Field::new("file", DataType::Utf8, false).with_metadata(HashMap::from([
                (
                    EXTENSION_TYPE_NAME_KEY.to_owned(),
                    "parquet.virtual.file_name".to_owned(),
                ),
                (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
            ]));
        assert_invalid_input(
            parse_virtual_column_field(&unknown_virtual).unwrap_err(),
            "Unsupported virtual column extension type",
        );

        // Non-virtual extension type name
        let non_virtual = Field::new("id", DataType::Int64, false).with_metadata(HashMap::from([
            (EXTENSION_TYPE_NAME_KEY.to_owned(), "arrow.uuid".to_owned()),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]));
        assert_invalid_input(
            parse_virtual_column_field(&non_virtual).unwrap_err(),
            "Unsupported virtual column extension type",
        );

        // Wrong case on known name
        let wrong_case = Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "parquet.virtual.RowNumber".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ]));
        assert_invalid_input(
            parse_virtual_column_field(&wrong_case).unwrap_err(),
            "Unsupported virtual column extension type",
        );

        // Raw field with valid name + Int64 but missing ARROW:extension:metadata (strict validation)
        for name in [RowNumber::NAME, RowGroupIndex::NAME] {
            let missing_meta = Field::new("v", DataType::Int64, false).with_metadata(
                HashMap::from([(EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned())]),
            );
            assert_invalid_input(
                parse_virtual_column_field(&missing_meta).unwrap_err(),
                "expects an empty string as metadata",
            );

            // Raw field with non-empty ARROW:extension:metadata
            let nonempty_meta =
                Field::new("v", DataType::Int64, false).with_metadata(HashMap::from([
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), "v1".to_owned()),
                ]));
            assert_invalid_input(
                parse_virtual_column_field(&nonempty_meta).unwrap_err(),
                "expects an empty string as metadata",
            );

            // Raw field with valid metadata "" but wrong DataType (Int32 / UInt64)
            for bad_ty in [DataType::Int32, DataType::UInt64] {
                let wrong_ty = Field::new("v", bad_ty, false).with_metadata(HashMap::from([
                    (EXTENSION_TYPE_NAME_KEY.to_owned(), name.to_owned()),
                    (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
                ]));
                assert_invalid_input(
                    parse_virtual_column_field(&wrong_ty).unwrap_err(),
                    "expected Int64",
                );
            }
        }
    }
}
