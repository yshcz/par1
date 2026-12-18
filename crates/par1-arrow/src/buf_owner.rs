//! Zero-copy ownership adapter wrapping immutable `arrow_buffer` storage for
//! `par1-ir`.

/// `par1_ir::BufOwner` wrapper retaining an immutable `arrow_buffer::Buffer`.
pub(crate) struct ArrowBufferOwner(arrow_buffer::Buffer);

impl ArrowBufferOwner {
    /// Wraps an immutable `arrow_buffer::Buffer` for zero-copy sharing with `par1-ir`.
    #[inline]
    pub(crate) fn new(buf: arrow_buffer::Buffer) -> Self {
        Self(buf)
    }
}

// SAFETY: [invariant] `arrow_buffer::Buffer` stores a reference-counted
// immutable heap allocation whose pointer and length stay unchanged across
// moves and calls.
#[expect(
    unsafe_code,
    reason = "zero-copy BufOwner adapter over immutable arrow_buffer::Buffer"
)]
unsafe impl par1_ir::BufOwner for ArrowBufferOwner {
    fn bytes(&self) -> &[u8] {
        self.0.as_slice()
    }

    fn allocation_offset(&self) -> usize {
        self.0.ptr_offset()
    }

    fn allocation_size(&self) -> usize {
        self.0
            .capacity()
            .max(self.0.ptr_offset().saturating_add(self.0.len()))
    }
}
