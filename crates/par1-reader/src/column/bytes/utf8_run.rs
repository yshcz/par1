//! Batched UTF-8 validation over contiguous PLAIN byte-array runs with
//! masked 4-byte length prefixes.

use par1_format::errors::{ParquetError, Result};
use par1_kernel::utf8::{validate_masked_u32, validate_run};

/// Error returned when strict UTF-8 validation fails on a string column.
pub(crate) fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in string column".to_string())
}

/// Accumulates physically contiguous PLAIN byte-array values for batched UTF-8
/// validation without ever touching unselected gaps.
///
/// ASCII length prefixes (`len & 0x8080_8080 == 0`) separate adjacent strings
/// directly in the page bytes; prefixes with a high byte are recorded in
/// `masked_prefixes` and masked out by [`validate_masked_u32`].
pub(crate) struct Utf8Run<const N: usize = 64> {
    span: Option<(usize, usize)>,
    masked_prefixes: [usize; N],
    num_masked_prefixes: usize,
}

impl<const N: usize> Default for Utf8Run<N> {
    #[inline]
    fn default() -> Self {
        Self {
            span: None,
            masked_prefixes: [0; N],
            num_masked_prefixes: 0,
        }
    }
}

impl<const N: usize> Utf8Run<N> {
    /// Validates and clears any accumulated span against `data`.
    #[inline]
    pub(crate) fn flush(&mut self, data: &[u8]) -> Result<()> {
        if let Some((start, end)) = self.span.take() {
            let nm = std::mem::take(&mut self.num_masked_prefixes);
            let ok = if nm == 0 {
                validate_run(&data[start..end])
            } else {
                validate_masked_u32(&data[start..end], &self.masked_prefixes[..nm])
            };
            if !ok {
                return Err(invalid_utf8());
            }
        }
        Ok(())
    }

    /// Extends the current contiguous span with the value at
    /// `val_start..val_end` (preceded by its 4-byte length prefix at
    /// `prefix_pos`), flushing automatically if a gap occurred or the masked
    /// prefix buffer is full.
    #[inline]
    pub(crate) fn push(
        &mut self,
        data: &[u8],
        prefix_pos: usize,
        val_start: usize,
        val_end: usize,
        high_prefix: bool,
    ) -> Result<()> {
        if let Some((run_start, run_end)) = self.span
            && prefix_pos == run_end
        {
            if high_prefix {
                if self.num_masked_prefixes == N {
                    self.flush(data)?;
                    self.span = Some((val_start, val_end));
                    return Ok(());
                }
                self.masked_prefixes[self.num_masked_prefixes] = prefix_pos - run_start;
                self.num_masked_prefixes += 1;
            }
            self.span = Some((run_start, val_end));
            return Ok(());
        }
        self.flush(data)?;
        self.span = Some((val_start, val_end));
        Ok(())
    }
}

#[cfg(debug_assertions)]
impl<const N: usize> Drop for Utf8Run<N> {
    fn drop(&mut self) {
        debug_assert!(
            self.span.is_none() || std::thread::panicking(),
            "Utf8Run dropped with unflushed UTF-8 span"
        );
    }
}
