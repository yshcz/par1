//! Non-dictionary column encoding selection and page cut planning for
//! encodings whose size is known only once values are encoded.
//!
//! The dictionary comes first wherever it is enabled; the encoding selected
//! here is the one pages fall back to.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{Encoding, PhysicalType};
use par1_kernel::delta::{DeltaBitPackEncoder, DeltaByteArrayEncoder, DeltaInt, DeltaLayout};

use crate::options::WriteOptions;

/// The encoding of the column `descr` when it does not use the dictionary:
/// the explicit override, or `PLAIN` (unless the legacy `parquet` v2 default
/// encoding compatibility mode is enabled).
pub(crate) fn fallback_encoding(descr: &ColumnDescriptor, props: &WriteOptions) -> Encoding {
    if let Some(encoding) = props.column_encoding(descr.path()) {
        return encoding;
    }

    if !props.legacy_v2_default_encodings() {
        return Encoding::PLAIN;
    }

    match descr.physical_type() {
        PhysicalType::BOOLEAN => Encoding::RLE,
        PhysicalType::INT32 | PhysicalType::INT64 => Encoding::DELTA_BINARY_PACKED,
        PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => Encoding::DELTA_BYTE_ARRAY,
        _ => Encoding::PLAIN,
    }
}

/// Validates the configured encoding for the physical type of `descr`,
/// returning [`ParquetError::NYI`] for encodings not implemented yet.
pub(crate) fn check_encoding(descr: &ColumnDescriptor, props: &WriteOptions) -> Result<()> {
    let Some(encoding) = props.column_encoding(descr.path()) else {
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
                return Err(ParquetError::nyi("par1 does not support ALP encoding yet"));
            }

            matches!(encoding, Encoding::PLAIN | Encoding::BYTE_STREAM_SPLIT)
        }
        // `INT96` writing is unsupported, matching `primitive::try_new`.
        PhysicalType::INT96 => false,
        // `ArrowWriter` encodes byte arrays itself
        PhysicalType::BYTE_ARRAY => {
            return match encoding {
                Encoding::PLAIN
                | Encoding::DELTA_LENGTH_BYTE_ARRAY
                | Encoding::DELTA_BYTE_ARRAY => Ok(()),
                _ => Err(ParquetError::general_fmt(format_args!(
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
        Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
            ParquetError::general("Cannot initialize this encoding through this function")
        }
        Encoding::ALP => ParquetError::general_fmt(format_args!(
            "Encoding {encoding} only supports FLOAT and DOUBLE, got {physical}"
        )),
        Encoding::BIT_PACKED => {
            ParquetError::nyi_fmt(format_args!("Encoding {encoding} is not supported"))
        }
        _ => ParquetError::nyi_fmt(format_args!(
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
    props: &WriteOptions,
) -> DeltaLayout {
    match props.column_delta_binary_packed(descr.path()) {
        Some(options) if descr.physical_type() != PhysicalType::BYTE_ARRAY => {
            // `WriteOptions::validate` checks the exact layouts `DeltaLayout` accepts.
            DeltaLayout::try_new(options.block_size(), options.mini_blocks_per_block())
                .expect("validated DeltaBinaryPackedOptions are valid layouts")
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

/// Open-ended delta encoder fed incrementally per page step.
pub(crate) trait OpenDeltaEncoder {
    const ENCODING: Encoding;

    fn begin_open(&mut self);
    fn finish_open(&mut self, staged: &mut Vec<u8>, out: &mut Vec<u8>);
    fn estimated_len(&self) -> usize;
}

impl<D: DeltaInt> OpenDeltaEncoder for DeltaBitPackEncoder<D> {
    const ENCODING: Encoding = Encoding::DELTA_BINARY_PACKED;

    fn begin_open(&mut self) {
        DeltaBitPackEncoder::begin_open(self);
    }

    fn finish_open(&mut self, staged: &mut Vec<u8>, out: &mut Vec<u8>) {
        DeltaBitPackEncoder::finish_open(self, staged, out);
        out.extend_from_slice(staged);
        staged.clear();
    }

    fn estimated_len(&self) -> usize {
        DeltaBitPackEncoder::estimated_len(self)
    }
}

impl OpenDeltaEncoder for DeltaByteArrayEncoder {
    const ENCODING: Encoding = Encoding::DELTA_BYTE_ARRAY;

    fn begin_open(&mut self) {
        DeltaByteArrayEncoder::begin_open(self);
    }

    fn finish_open(&mut self, staged: &mut Vec<u8>, out: &mut Vec<u8>) {
        DeltaByteArrayEncoder::finish_open(self, staged, out);
    }

    fn estimated_len(&self) -> usize {
        DeltaByteArrayEncoder::estimated_len(self)
    }
}

/// Incremental page state for an open-ended delta encoder whose encoded size
/// is checked every [`CUT_STEP`] values.
#[derive(Debug)]
pub(crate) struct OpenDelta<E> {
    pub(crate) encoder: Box<E>,
    pub(crate) staged: Vec<u8>,
    cut: PageCut,
}

impl<E: OpenDeltaEncoder> OpenDelta<E> {
    pub(crate) fn new(mut encoder: E, page_bytes: usize) -> Self {
        encoder.begin_open();
        Self {
            encoder: Box::new(encoder),
            staged: Vec::new(),
            cut: PageCut::new(page_bytes),
        }
    }

    /// Maximum values accepted by the next incremental step, or `usize::MAX`
    /// when `force` finishes an in-progress nested row.
    pub(crate) fn step_values(&self, force: bool) -> usize {
        if force {
            usize::MAX
        } else {
            self.cut.step_values()
        }
    }

    /// Advances the page cut tracker after appending `values` valid entries.
    pub(crate) fn took(&mut self, values: usize) {
        self.cut.took(values, self.encoder.estimated_len());
    }

    /// Estimated encoded length of the open delta page in bytes.
    pub(crate) fn estimated_len(&self) -> usize {
        self.encoder.estimated_len()
    }

    /// Finalizes the open delta page into `out` and immediately opens the next.
    pub(crate) fn finish(&mut self, out: &mut Vec<u8>) {
        self.encoder.finish_open(&mut self.staged, out);
        self.encoder.begin_open();
        self.cut.reset();
    }

    /// Drops the open page without emitting bytes.
    pub(crate) fn clear(&mut self) {
        self.encoder.begin_open();
        self.staged.clear();
        self.cut.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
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
                SchemaType::from(leaf)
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
            ("t", &[]),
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
                let props = WriteOptions::new().with_encoding(encoding);
                let result = check_encoding(descr, &props);
                assert_eq!(result.is_ok(), ok.contains(&i), "{column} {encoding}");
            }

            let alp = WriteOptions::new().with_encoding(Encoding::ALP);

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
