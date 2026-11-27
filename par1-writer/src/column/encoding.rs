//! Non-dictionary column encoding selection and page cut planning for
//! encodings whose size is known only once values are encoded.
//!
//! The dictionary comes first wherever it is enabled; the encoding selected
//! here is the one pages fall back to.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{Encoding, Type as PhysicalType};
use par1_kernel::delta::{DeltaInt, DeltaLayout};

use crate::properties::{WriterProperties, WriterVersion};

/// The encoding of the column `descr` when it does not use the dictionary:
/// the property override, or the default for the physical type and writer version.
pub(crate) fn fallback_encoding(descr: &ColumnDescriptor, props: &WriterProperties) -> Encoding {
    if let Some(encoding) = props.encoding(descr.path()) {
        return encoding;
    }

    match (descr.physical_type(), props.writer_version()) {
        (PhysicalType::BOOLEAN, WriterVersion::PARQUET_2_0) => Encoding::RLE,
        (PhysicalType::INT32 | PhysicalType::INT64, WriterVersion::PARQUET_2_0) => {
            Encoding::DELTA_BINARY_PACKED
        }
        (
            PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY,
            WriterVersion::PARQUET_2_0,
        ) => Encoding::DELTA_BYTE_ARRAY,
        _ => Encoding::PLAIN,
    }
}

/// Validates the configured encoding for the physical type of `descr`,
/// returning [`ParquetError::NYI`] for encodings not implemented yet.
pub(crate) fn check_encoding(descr: &ColumnDescriptor, props: &WriterProperties) -> Result<()> {
    let Some(encoding) = props.encoding(descr.path()) else {
        return Ok(());
    };

    let physical = descr.physical_type();
    let accepted = match physical {
        PhysicalType::BOOLEAN => matches!(encoding, Encoding::PLAIN | Encoding::RLE),
        PhysicalType::INT32 | PhysicalType::INT64 => matches!(
            encoding,
            Encoding::PLAIN | Encoding::DELTA_BINARY_PACKED | Encoding::BYTE_STREAM_SPLIT
        ),
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            if encoding == Encoding::ALP {
                return Err(ParquetError::NYI(
                    "par1 does not support ALP encoding yet".to_string(),
                ));
            }

            matches!(encoding, Encoding::PLAIN | Encoding::BYTE_STREAM_SPLIT)
        }
        PhysicalType::INT96 => encoding == Encoding::PLAIN,
        // `ArrowWriter` encodes byte arrays itself
        PhysicalType::BYTE_ARRAY => {
            return match encoding {
                Encoding::PLAIN
                | Encoding::DELTA_LENGTH_BYTE_ARRAY
                | Encoding::DELTA_BYTE_ARRAY => Ok(()),
                _ => Err(ParquetError::General(format!(
                    "unsupported encoding {encoding} for byte array"
                ))),
            };
        }
        PhysicalType::FIXED_LEN_BYTE_ARRAY => matches!(
            encoding,
            Encoding::PLAIN | Encoding::DELTA_BYTE_ARRAY | Encoding::BYTE_STREAM_SPLIT
        ),
    };

    if accepted {
        return Ok(());
    }

    #[expect(deprecated, reason = "BIT_PACKED is rejected here")]
    let error = match encoding {
        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => ParquetError::General(
            "Cannot initialize this encoding through this function".to_string(),
        ),
        Encoding::ALP => ParquetError::General(format!(
            "Encoding {encoding} only supports FLOAT and DOUBLE, got {physical}"
        )),
        Encoding::BIT_PACKED => ParquetError::NYI(format!("Encoding {encoding} is not supported")),
        _ => ParquetError::NYI(format!(
            "Encoding {encoding} is not supported for physical type {physical:?}"
        )),
    };

    Err(error)
}

/// The `DELTA_BINARY_PACKED` layout of the integers of `descr`, and of its
/// prefix and suffix lengths if it is a `FIXED_LEN_BYTE_ARRAY` column.
///
/// Byte array columns always use the default layout: `parquet`'s
/// `ArrowWriter` ignores the options for them.
pub(crate) fn delta_layout<T: DeltaInt>(
    descr: &ColumnDescriptor,
    props: &WriterProperties,
) -> DeltaLayout {
    match props.delta_binary_packed_encoder_options(descr.path()) {
        Some(options) if descr.physical_type() != PhysicalType::BYTE_ARRAY => {
            // The options accept exactly the layouts `DeltaLayout` does
            DeltaLayout::try_new(options.block_size(), options.mini_blocks_per_block())
                .expect("DeltaBinaryPackedEncoderOptions are valid layouts")
        }
        _ => DeltaLayout::default_for::<T>(),
    }
}

/// Values between checks of the estimated size of a page whose size is
/// known only once its values are encoded (1024 values per check).
pub(crate) const CUT_STEP: usize = 1024;

/// When a page of an encoding with a running size estimate is full: at the
/// first multiple of [`CUT_STEP`] values at which the estimate reaches the
/// data page size limit. As the checks fall at fixed value counts of the
/// page, the page ends at the same value however the rows are split into
/// batches.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PageCut {
    limit: usize,
    values: usize,
    full: bool,
}

impl PageCut {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit,
            values: 0,
            full: false,
        }
    }

    /// The most values of the next step: none once the page is full, which
    /// takes only the nulls before the next value.
    pub(crate) fn step_values(&self) -> usize {
        if self.full {
            0
        } else {
            CUT_STEP - self.values % CUT_STEP
        }
    }

    /// Records `n` more values of the page, after which its size is
    /// estimated at `estimate` bytes.
    pub(crate) fn took(&mut self, n: usize, estimate: usize) {
        let before = self.values / CUT_STEP;
        self.values += n;
        if self.values / CUT_STEP > before && estimate >= self.limit {
            self.full = true;
        }
    }

    pub(crate) fn reset(&mut self) {
        self.values = 0;
        self.full = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, Type};
    use par1_format::types::Repetition;

    fn columns() -> SchemaDescriptor {
        let leaves = [
            ("b", PhysicalType::BOOLEAN),
            ("i", PhysicalType::INT32),
            ("l", PhysicalType::INT64),
            ("t", PhysicalType::INT96),
            ("f", PhysicalType::FLOAT),
            ("d", PhysicalType::DOUBLE),
            ("s", PhysicalType::BYTE_ARRAY),
            ("x", PhysicalType::FIXED_LEN_BYTE_ARRAY),
        ];
        let fields = leaves
            .into_iter()
            .map(|(name, physical)| {
                let leaf = PrimitiveType::builder(name, physical)
                    .with_repetition(Repetition::REQUIRED)
                    .with_length((name == "x").then_some(3))
                    .build()
                    .unwrap();
                Type::from(leaf)
            })
            .collect();
        let message = GroupType::builder("m").with_fields(fields).build().unwrap();
        SchemaDescriptor::new(message)
    }

    #[test]
    fn accepted_encodings_are_those_of_the_reference() {
        let schema = columns();
        let encodings = [
            Encoding::PLAIN,
            Encoding::RLE,
            Encoding::DELTA_BINARY_PACKED,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::BYTE_STREAM_SPLIT,
        ];
        let accepted = [
            ("b", &[0, 1][..]),
            ("i", &[0, 2, 5]),
            ("l", &[0, 2, 5]),
            ("t", &[0]),
            ("f", &[0, 5]),
            ("d", &[0, 5]),
            ("s", &[0, 3, 4]),
            ("x", &[0, 4, 5]),
        ];

        for (column, ok) in accepted {
            let descr = schema
                .columns()
                .iter()
                .find(|c| c.name() == column)
                .unwrap();

            for (i, &encoding) in encodings.iter().enumerate() {
                let props = WriterProperties::builder().set_encoding(encoding).build();
                let result = check_encoding(descr, &props);
                assert_eq!(result.is_ok(), ok.contains(&i), "{column} {encoding}");
            }

            let alp = WriterProperties::builder()
                .set_encoding(Encoding::ALP)
                .build();

            assert!(check_encoding(descr, &alp).is_err());
        }
    }

    #[test]
    fn cuts_fall_at_steps() {
        let mut cut = PageCut::new(100);
        cut.took(CUT_STEP - 1, 1000);
        assert_eq!(cut.step_values(), 1);
        cut.took(1, 99);
        assert_eq!(cut.step_values(), CUT_STEP);
        cut.took(5, 1000);
        assert_eq!(cut.step_values(), CUT_STEP - 5);
        cut.took(CUT_STEP - 5, 100);
        assert_eq!(cut.step_values(), 0);
        cut.reset();
        assert_eq!(cut.step_values(), CUT_STEP);
    }
}
