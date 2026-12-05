//! Incremental UTF-8 run validation across contiguous PLAIN byte-array spans.

use par1_format::errors::Result;
use par1_kernel::utf8::validate_run;

use super::invalid_utf8;

#[derive(Clone, Copy)]
pub(super) enum Utf8Check {
    None,
    Immediate,
    Run,
}

impl Utf8Check {
    pub(super) fn immediate(utf8: bool) -> Self {
        if utf8 { Self::Immediate } else { Self::None }
    }

    pub(super) fn run(utf8: bool) -> Self {
        if utf8 { Self::Run } else { Self::None }
    }
}

#[derive(Default)]
pub(super) struct Utf8Run(Option<(usize, usize)>);

impl Utf8Run {
    #[inline]
    pub(super) fn flush(&mut self, data: &[u8]) -> Result<()> {
        if let Some((start, end)) = self.0.take()
            && !validate_run(&data[start..end])
        {
            return Err(invalid_utf8());
        }
        Ok(())
    }

    #[inline]
    pub(super) fn extend(&mut self, start: usize, end: usize) {
        if let Some((_, prev_end)) = self.0.as_mut() {
            debug_assert_eq!(*prev_end, start);
            *prev_end = end;
        } else {
            self.0 = Some((start, end));
        }
    }
}
