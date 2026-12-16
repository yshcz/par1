//! Single exhaustion and error-poisoning guard shared by flat and nested leaf
//! column chunk decoders.

use par1_format::errors::{ParquetError, Result};

/// Wraps an inner leaf reader and permanently marks it spent if any guarded
/// operation returns an error or unwinds with a panic.
pub(crate) struct SpentGuard<T> {
    inner: T,
    spent: bool,
    message: &'static str,
}

impl<T> SpentGuard<T> {
    #[inline]
    pub(crate) fn new(inner: T, message: &'static str) -> Self {
        Self {
            inner,
            spent: false,
            message,
        }
    }

    #[inline]
    pub(crate) fn get(&self) -> &T {
        &self.inner
    }

    #[inline]
    pub(crate) fn get_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Runs `f` on the wrapped reader unless an earlier guarded call failed or
    /// panicked.
    #[inline]
    pub(crate) fn run<R>(&mut self, f: impl FnOnce(&mut T) -> Result<R>) -> Result<R> {
        if self.spent {
            return Err(ParquetError::general(self.message));
        }
        self.spent = true;
        let out = f(&mut self.inner)?;
        self.spent = false;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisons_after_error_and_panic() {
        let mut g = SpentGuard::new(0usize, "reader spent");
        assert_eq!(
            g.run(|v| {
                *v += 1;
                Ok(*v)
            })
            .unwrap(),
            1
        );
        assert!(g.run::<()>(|_| Err(ParquetError::general("boom"))).is_err());
        assert!(g.run(|v| Ok(*v)).is_err());

        let mut p = SpentGuard::new(0usize, "reader spent");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = p.run::<()>(|_| panic!("boom"));
        }));
        assert!(caught.is_err());
        assert!(p.run(|v| Ok(*v)).is_err());
    }
}
