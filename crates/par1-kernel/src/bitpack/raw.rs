//! Bounded unaligned-load kernels for bit-packed streams.
//!
//! Every entry point validates the exact input byte requirement once up front
//! before running its hot unaligned-load loop.

/// Invokes `f(bit_index, value)` in ascending bit order for each set bit in
/// `sel_word`, reading the `bw`-bit (`1..=32`) value at `base_idx + bit_index`
/// with a single entry bounds check.
#[expect(
    unsafe_code,
    reason = "unaligned u64 bit-packed load after single entry bounds check"
)]
#[inline(always)]
pub(super) fn for_each_selected_fast<E>(
    backing: &[u8],
    bw: usize,
    mask_w: u64,
    base_idx: usize,
    mut sel_word: u64,
    mut f: impl FnMut(usize, u32) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    if sel_word == 0 {
        return Ok(());
    }
    assert!((1..=32).contains(&bw));
    let max_bit_idx = 63 - sel_word.leading_zeros() as usize;
    let end = base_idx
        .checked_add(max_bit_idx)
        .and_then(|last| last.checked_mul(bw))
        .and_then(|bit| (bit >> 3).checked_add(8))
        .expect("bit-packed selection offset overflow");
    assert!(end <= backing.len());
    let ptr = backing.as_ptr();
    while sel_word != 0 {
        let i = sel_word.trailing_zeros() as usize;
        sel_word &= sel_word - 1;
        let bit = (base_idx + i) * bw;
        let byte = bit >> 3;
        let shift = (bit & 7) as u32;
        // SAFETY: [local] `i <= max_bit_idx`, so `bit` does not overflow,
        // `byte + 8 <= end <= backing.len()`, and `shift + bw <= 39 <= 64`.
        let raw = u64::from_le(unsafe { ptr.add(byte).cast::<u64>().read_unaligned() });
        f(i, ((raw >> shift) & mask_w) as u32)?;
    }
    Ok(())
}

/// Bounds-checked loader for aligned 8-value narrow (`W = 1..=8`) bit-packed
/// groups, validating exact byte bounds once at construction so callers can
/// drive a single loop counter inside [`crate::buffers::InitCursor::write_arrays_with`].
pub(crate) struct NarrowGroups8<'a, const W: usize> {
    stream: &'a [u8],
    first_byte: usize,
    groups: usize,
}

impl<'a, const W: usize> NarrowGroups8<'a, W> {
    #[inline(always)]
    pub(super) fn try_new(
        data: &'a [u8],
        stream: &'a [u8],
        pos: usize,
        len: usize,
    ) -> Option<Self> {
        const { assert!(W >= 1 && W <= 8) };
        if !pos.is_multiple_of(8) || data.len() > stream.len() {
            return None;
        }
        let first_byte = (pos / 8).checked_mul(W)?;
        let max_groups = (len / 8).min(data.len().saturating_sub(first_byte) / W);
        let groups = if matches!(W, 1 | 2 | 4 | 8) {
            max_groups
        } else {
            let rem = stream.len().saturating_sub(first_byte).checked_sub(8)?;
            max_groups.min(rem / W + 1)
        };
        (groups > 0).then_some(Self {
            stream,
            first_byte,
            groups,
        })
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.groups
    }

    /// Loads the `g`-th aligned 8-value narrow group (`g < self.len()`).
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned narrow group load within validated NarrowGroups8 bounds"
    )]
    pub(crate) fn load(&self, g: usize) -> u64 {
        assert!(g < self.groups);
        // SAFETY: [invariant] `g < self.groups`, so `first_byte + g * W + load_width <= stream.len()`.
        unsafe {
            let p = self.stream.as_ptr().add(self.first_byte + g * W);
            match W {
                1 => u64::from(p.read()),
                2 => u64::from(u16::from_le(p.cast::<u16>().read_unaligned())),
                4 => u64::from(u32::from_le(p.cast::<u32>().read_unaligned())),
                _ => u64::from_le(p.cast::<u64>().read_unaligned()),
            }
        }
    }
}

/// Invokes `f(value)` for `len` consecutive `w`-bit (`1..=8`) values starting
/// at `pos` with unchecked unaligned 8-byte loads after validating bounds once.
#[expect(
    unsafe_code,
    reason = "unaligned u64 tail load after single entry bounds check"
)]
#[inline(always)]
pub(super) fn for_each_narrow_tail_fast<E>(
    w: usize,
    stream: &[u8],
    pos: usize,
    len: usize,
    mut f: impl FnMut(u32) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    assert!((1..=8).contains(&w));
    if len == 0 {
        return Ok(());
    }
    let last_byte = pos
        .checked_add(len - 1)
        .and_then(|last| last.checked_mul(w))
        .and_then(|bit| (bit >> 3).checked_add(8))
        .expect("narrow tail offset overflow");
    assert!(last_byte <= stream.len());
    let mask = (1u64 << w) - 1;
    let ptr = stream.as_ptr();
    let mut bit = pos * w;
    for _ in 0..len {
        // SAFETY: [local] `(bit >> 3) + 8 <= last_byte <= stream.len()` for all `0..len`.
        let word = u64::from_le(unsafe { ptr.add(bit >> 3).cast::<u64>().read_unaligned() });
        f(((word >> (bit & 7)) & mask) as u32)?;
        bit += w;
    }
    Ok(())
}

/// Bounds-checked loader of `K` 16-byte slices per strided group (`k < groups`).
#[cfg(target_arch = "x86_64")]
pub(super) struct StridedChunks16<'a, const K: usize> {
    src: &'a [u8],
    stride: usize,
    groups: usize,
    offs: [usize; K],
}

#[cfg(target_arch = "x86_64")]
impl<'a, const K: usize> StridedChunks16<'a, K> {
    #[inline(always)]
    pub(super) fn try_new(
        data: &'a [u8],
        start: usize,
        stride: usize,
        groups: usize,
        offs: [usize; K],
    ) -> Option<Self> {
        let src = data.get(start..)?;
        if groups > 0 {
            let max_off = offs.into_iter().max().unwrap_or(0);
            let needed = (groups - 1)
                .checked_mul(stride)?
                .checked_add(max_off)?
                .checked_add(16)?;
            if src.len() < needed {
                return None;
            }
        }
        Some(Self {
            src,
            stride,
            groups,
            offs,
        })
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.groups
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked 16-byte chunk references within validated StridedChunks16 bounds"
    )]
    pub(super) fn load(&self, k: usize) -> [&'a [u8; 16]; K] {
        assert!(k < self.groups);
        // SAFETY: [invariant] `k < self.groups`, so `k * stride + offs[i] + 16 <= self.src.len()`.
        unsafe {
            let p = self.src.as_ptr().add(k * self.stride);
            std::array::from_fn(|i| &*p.add(self.offs[i]).cast::<[u8; 16]>())
        }
    }
}

/// Bounds-checked loader for 32-value bit-packed groups at runtime width
/// `17..=31`, verifying exact input byte length once at construction.
#[cfg(any(target_arch = "x86_64", test))]
pub(super) struct WideGroups32<'a> {
    src: &'a [u8],
    w: usize,
    stride: usize,
    groups: usize,
}

#[cfg(any(target_arch = "x86_64", test))]
impl<'a> WideGroups32<'a> {
    #[inline(always)]
    pub(super) fn new(w: usize, src: &'a [u8], groups: usize) -> Self {
        assert!((17..=31).contains(&w));
        let stride = 4 * w;
        let need = groups
            .checked_mul(stride)
            .expect("bitpack src length overflow");
        assert!(src.len() >= need);
        Self {
            src,
            w,
            stride,
            groups,
        }
    }

    /// Unpacks the `g`-th 32-value group (`g < self.groups`).
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned u64/u128 group loads within validated WideGroups32 bounds"
    )]
    pub(super) fn load(&self, g: usize) -> [u32; 32] {
        assert!(g < self.groups);
        let w = self.w;
        let mask = (1u64 << w) - 1;
        let w4 = 4 * w;
        // SAFETY: [invariant] `g < self.groups`, so `g * stride + stride <= src.len()`.
        // For `17 <= w <= 31`, `stride = 4 * w >= 68` and `((28 * w) >> 3) + 8 <= stride`.
        let base = unsafe { self.src.as_ptr().add(g * self.stride) };
        let mut vals = [0u32; 32];
        let mut bit = 0usize;
        for j in 0..7 {
            for lane in 0..4 {
                let b = bit + lane * w;
                // SAFETY: [local] `b <= 27 * w`, so `(b >> 3) + 8 <= stride`.
                let x = u64::from_le(unsafe { base.add(b >> 3).cast::<u64>().read_unaligned() });
                vals[j * 4 + lane] = ((x >> (b & 7)) & mask) as u32;
            }
            bit += w4;
        }
        // SAFETY: [local] `bit == 28 * w`, so `(bit >> 3) + 8 <= stride` and `stride >= 16`.
        let (x28, tail) = unsafe {
            (
                u64::from_le(base.add(bit >> 3).cast::<u64>().read_unaligned()),
                u128::from_le(base.add(self.stride - 16).cast::<u128>().read_unaligned()),
            )
        };
        vals[28] = ((x28 >> (bit & 7)) & mask) as u32;
        vals[29] = (((tail >> (128 - 3 * w)) as u64) & mask) as u32;
        vals[30] = (((tail >> (128 - 2 * w)) as u64) & mask) as u32;
        vals[31] = (((tail >> (128 - w)) as u64) & mask) as u32;
        vals
    }
}
