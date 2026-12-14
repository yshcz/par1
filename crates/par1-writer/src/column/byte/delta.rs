//! The non-dictionary encodings of byte array columns other than PLAIN:
//! `DELTA_LENGTH_BYTE_ARRAY` pages, planned like PLAIN pages and encoded
//! when complete, and `DELTA_BYTE_ARRAY` pages, encoded as their rows are
//! taken and cut on their running size estimate. Both take runs of valid
//! values of the Arrow arrays: offsets windows, gathered ranges with nulls,
//! or the values of views.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Encoding;
use par1_ir::Mask;

use super::super::encoding::{PageCut, delta_layout, fallback_encoding};
use super::input::{ByteSource, Gather, Keyed, Offsets, Views};
use super::stats::ByteMinMax;
use crate::column::mask_window;
use crate::options::WriteOptions;
use par1_kernel::delta::{DeltaByteArrayEncoder, DeltaLengthEncoder};
use par1_kernel::stats::Extremes;
use par1_kernel::validity::valid_runs;

/// The encoding of the pages of a byte array column that do not use the
/// dictionary.
#[derive(Debug)]
pub(crate) enum Fallback {
    Plain,
    Length(Box<DeltaLengthEncoder>),
    /// Encoded as the rows are taken, the prefix lengths to `staged`.
    Delta {
        encoder: Box<DeltaByteArrayEncoder>,
        staged: Vec<u8>,
        cut: PageCut,
        /// Min and max of the open page.
        page: ByteMinMax,
    },
}

impl Fallback {
    pub(crate) fn try_new(descr: &ColumnDescriptor, props: &WriteOptions) -> Result<Self> {
        let layout = delta_layout::<i32>(descr, props);

        Ok(match fallback_encoding(descr, props) {
            Encoding::PLAIN => Self::Plain,
            Encoding::DELTA_LENGTH_BYTE_ARRAY => {
                Self::Length(Box::new(DeltaLengthEncoder::new(layout)))
            }
            Encoding::DELTA_BYTE_ARRAY => {
                let mut encoder = DeltaByteArrayEncoder::new(layout);
                encoder.begin_open();
                Self::Delta {
                    encoder: Box::new(encoder),
                    staged: Vec::new(),
                    cut: PageCut::new(props.column_data_page_bytes(descr.path())),
                    page: ByteMinMax::default(),
                }
            }
            e => {
                return Err(ParquetError::nyi_fmt(format_args!(
                    "par1 cannot write BYTE_ARRAY as {e}"
                )));
            }
        })
    }

    pub(crate) fn encoding(&self) -> Encoding {
        match self {
            Self::Plain => Encoding::PLAIN,
            Self::Length(_) => Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Self::Delta { .. } => Encoding::DELTA_BYTE_ARRAY,
        }
    }

    /// Drops the open page.
    pub(crate) fn clear(&mut self) {
        if let Self::Delta {
            encoder,
            staged,
            cut,
            page,
        } = self
        {
            encoder.begin_open();
            staged.clear();
            cut.reset();
            page.clear();
        }
    }
}

/// The delta encodings of the values of a [`ByteSource`]. `nulls` is the
/// array's validity if the rows `start..start + len` have nulls.
pub(crate) trait DeltaSource<'a>: ByteSource<'a> {
    /// Appends the valid values to a `DELTA_BYTE_ARRAY` page begun open,
    /// whose prefix lengths go to `staged`.
    fn put_delta(
        &self,
        encoder: &mut DeltaByteArrayEncoder,
        staged: &mut Vec<u8>,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        gather: &mut Gather,
    ) -> Result<()>;

    /// Appends the lengths (`bytes == false`) or then the bytes of the
    /// valid values to a `DELTA_LENGTH_BYTE_ARRAY` page.
    #[expect(clippy::too_many_arguments, reason = "the two passes share one loop")]
    fn put_length(
        &self,
        encoder: &mut DeltaLengthEncoder,
        out: &mut Vec<u8>,
        bytes: bool,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        gather: &mut Gather,
    ) -> Result<()>;

    /// Adds the valid values to `acc`.
    fn extremes(
        &self,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        acc: &mut Option<Extremes<'a>>,
    ) -> Result<()>;
}

#[inline(never)]
pub(super) fn extremes_erased<'a>(
    src: &dyn ByteSource<'a>,
    nulls: Option<Mask<'_>>,
    start: usize,
    len: usize,
    acc: &mut Option<Extremes<'a>>,
) -> Result<()> {
    for (s, e) in valid_runs(mask_window(nulls, start, len)?, len) {
        let (s, e) = (start + s, start + e);
        let ext = acc.get_or_insert_with(|| Extremes::new(src.value(s)));
        let mut x = *ext;
        for i in s..e {
            x.push(src.value(i));
        }

        *ext = x;
    }
    Ok(())
}

impl<'a, O: par1_ir::Offset> DeltaSource<'a> for Offsets<'a, O> {
    fn put_delta(
        &self,
        encoder: &mut DeltaByteArrayEncoder,
        staged: &mut Vec<u8>,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        gather: &mut Gather,
    ) -> Result<()> {
        let window = |s: usize, e: usize| &self.offsets[start + s..=start + e];
        let Some(nulls) = nulls else {
            return encoder.put(staged, window(0, len), self.data);
        };

        match self.gather_pairs(nulls, start, len, &mut gather.pairs) {
            Some(base) => encoder.put_pairs(staged, &gather.pairs, &self.data[base..]),
            None => valid_runs(mask_window(Some(nulls), start, len)?, len)
                .try_for_each(|(s, e)| encoder.put(staged, window(s, e), self.data)),
        }
    }

    fn put_length(
        &self,
        encoder: &mut DeltaLengthEncoder,
        out: &mut Vec<u8>,
        bytes: bool,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        gather: &mut Gather,
    ) -> Result<()> {
        let data = self.data;
        let mut window = |encoder: &mut DeltaLengthEncoder, s: usize, e: usize| {
            let offsets = &self.offsets[start + s..=start + e];
            match bytes {
                false => encoder.put_lengths(out, offsets, data),
                true => encoder.put_bytes(out, offsets, data),
            }
        };

        let Some(nulls) = nulls else {
            return window(encoder, 0, len);
        };

        match self.gather_pairs(nulls, start, len, &mut gather.pairs) {
            Some(base) => match bytes {
                false => encoder.put_lengths_pairs(out, &gather.pairs, &data[base..]),
                true => encoder.put_bytes_pairs(out, &gather.pairs, &data[base..]),
            },
            None => valid_runs(mask_window(Some(nulls), start, len)?, len)
                .try_for_each(|(s, e)| window(encoder, s, e)),
        }
    }

    fn extremes(
        &self,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        acc: &mut Option<Extremes<'a>>,
    ) -> Result<()> {
        extremes_erased(self, nulls, start, len, acc)
    }
}

impl<'a> DeltaSource<'a> for Views<'a, '_> {
    fn put_delta(
        &self,
        encoder: &mut DeltaByteArrayEncoder,
        staged: &mut Vec<u8>,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        _gather: &mut Gather,
    ) -> Result<()> {
        valid_runs(mask_window(nulls, start, len)?, len).try_for_each(|(s, e)| {
            encoder.put_slices(staged, (start + s..start + e).map(|i| self.value(i)))
        })
    }

    fn put_length(
        &self,
        encoder: &mut DeltaLengthEncoder,
        out: &mut Vec<u8>,
        bytes: bool,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        _gather: &mut Gather,
    ) -> Result<()> {
        valid_runs(mask_window(nulls, start, len)?, len).try_for_each(|(s, e)| {
            let values = (start + s..start + e).map(|i| self.value(i));
            match bytes {
                false => encoder.put_lengths_slices(out, values),
                true => encoder.put_bytes_slices(out, values),
            }
        })
    }

    fn extremes(
        &self,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        acc: &mut Option<Extremes<'a>>,
    ) -> Result<()> {
        extremes_erased(self, nulls, start, len, acc)
    }
}

impl<'a> DeltaSource<'a> for Keyed<'a, '_> {
    fn put_delta(
        &self,
        encoder: &mut DeltaByteArrayEncoder,
        staged: &mut Vec<u8>,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        _gather: &mut Gather,
    ) -> Result<()> {
        valid_runs(mask_window(nulls, start, len)?, len).try_for_each(|(s, e)| {
            encoder.put_slices(staged, (start + s..start + e).map(|i| self.value(i)))
        })
    }

    fn put_length(
        &self,
        encoder: &mut DeltaLengthEncoder,
        out: &mut Vec<u8>,
        bytes: bool,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        _gather: &mut Gather,
    ) -> Result<()> {
        valid_runs(mask_window(nulls, start, len)?, len).try_for_each(|(s, e)| {
            let values = (start + s..start + e).map(|i| self.value(i));
            match bytes {
                false => encoder.put_lengths_slices(out, values),
                true => encoder.put_bytes_slices(out, values),
            }
        })
    }

    fn extremes(
        &self,
        nulls: Option<Mask<'_>>,
        start: usize,
        len: usize,
        acc: &mut Option<Extremes<'a>>,
    ) -> Result<()> {
        extremes_erased(self, nulls, start, len, acc)
    }
}
