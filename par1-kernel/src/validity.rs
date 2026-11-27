//! Validity bitmap runs and branchless compaction kernels.

use arrow_buffer::NullBuffer;
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::bit_iterator::BitSliceIterator;

/// The runs of valid rows of `offset..offset + len`, relative to `offset`.
pub enum Runs<'a> {
    All(Option<(usize, usize)>),
    Some(BitSliceIterator<'a>),
}

impl Iterator for Runs<'_> {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<(usize, usize)> {
        match self {
            Self::All(run) => run.take(),
            Self::Some(iter) => iter.next(),
        }
    }
}

/// Returns an iterator over contiguous `(start, end)` runs of valid rows in
/// `offset..offset + len`, with indices relative to `offset`.
pub fn valid_runs(nulls: Option<&NullBuffer>, offset: usize, len: usize) -> Runs<'_> {
    match nulls {
        Some(n) if n.null_count() > 0 => Runs::Some(BitSliceIterator::new(
            n.validity(),
            n.offset() + offset,
            len,
        )),
        _ => Runs::All((len > 0).then_some((0, len))),
    }
}

/// The longest prefix of the rows `offset..offset + rows` with at most
/// `max_values` valid values, as `(rows, valid_values)`. It ends right before
/// the first valid value past `max_values`, so it includes the nulls in
/// front of that value.
pub fn prefix_with_values(
    nulls: Option<&NullBuffer>,
    offset: usize,
    rows: usize,
    max_values: usize,
) -> (usize, usize) {
    let Some(nulls) = nulls.filter(|n| n.null_count() > 0) else {
        let n = rows.min(max_values);
        return (n, n);
    };

    let start = nulls.offset() + offset;
    let valid = nulls.buffer().count_set_bits_offset(start, rows);

    if valid <= max_values {
        return (rows, valid);
    }

    let mut taken = 0;
    for (s, e) in BitSliceIterator::new(nulls.validity(), start, rows) {
        if taken + (e - s) > max_values {
            return (s + (max_values - taken), max_values);
        }
        taken += e - s;
    }

    // Not reached: the runs hold `valid > max_values` values
    (rows, taken)
}

/// Appends `map(v)` for each valid value `v` of `values` to `out`, in order.
///
/// When `nulls` is `Some((buf, offset))`, bit `offset + i` of `buf` selects
/// `values[i]`; when `None`, every value of `values` is mapped.
#[inline(always)]
pub fn compact_into<T: Copy, O: Copy>(
    values: &[T],
    nulls: Option<(&NullBuffer, usize)>,
    out: &mut Vec<O>,
    map: impl Fn(T) -> O,
) {
    match nulls {
        Some((nulls, offset)) => {
            let chunks = BitChunks::new(nulls.validity(), nulls.offset() + offset, values.len());
            let valid = count_set_bits(&chunks);
            out.reserve(valid);
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
            // SAFETY: the reserve makes `dst` writable for the `valid` set bits
            // of `chunks`
            unsafe { compact::<T, O, false>(&chunks, valid, values, dst, map) };
            // SAFETY: `compact` initialized the `valid` values after the length
            unsafe { out.set_len(out.len() + valid) };
        }
        None => {
            out.reserve(values.len());
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
            for (i, &v) in values.iter().enumerate() {
                // SAFETY: the reserve makes `dst` writable for `values.len()` values
                unsafe { dst.add(i).write(map(v)) };
            }
            // SAFETY: the loop initialized `values.len()` values after the length
            unsafe { out.set_len(out.len() + values.len()) };
        }
    }
}

pub(crate) fn count_set_bits(chunks: &BitChunks<'_>) -> usize {
    let words = chunks
        .iter()
        .map(|w| w.count_ones() as usize)
        .sum::<usize>();
    words + chunks.remainder_bits().count_ones() as usize
}

/// For each byte value, the positions of its set bits in ascending order,
/// one per byte from the low byte, and zero after them.
static SET_BITS: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let (mut packed, mut k, mut bit) = (0u64, 0, 0);
        while bit < 8 {
            if b & (1 << bit) != 0 {
                packed |= bit << (8 * k);
                k += 1;
            }
            bit += 1;
        }
        table[b] = packed;
        b += 1;
    }
    table
};

/// Words with at most this many valid rows are compacted one valid row at a
/// time; denser ones one byte of the word at a time.
pub(crate) const SPARSE_WORD: u32 = 16;

/// Writes `f(v)` to `dst`, in order, for each value `v` of `src` whose bit in
/// `chunks` is set, of which there are `valid`.
///
/// # Safety
///
/// `chunks` has the bits of `src`, `valid` of them set, and `dst` is
/// writable, unaligned, for `valid` values. With `COPY`, the bytes of `f(v)`
/// are those of `v`.
#[inline(always)]
pub(crate) unsafe fn compact<T: Copy, O: Copy, const COPY: bool>(
    chunks: &BitChunks<'_>,
    valid: usize,
    src: &[T],
    dst: *mut O,
    f: impl Fn(T) -> O,
) {
    let (words, tail) = src.as_chunks::<64>();
    let mut k = 0;

    for (w, rows) in chunks.iter().zip(words) {
        k += if k + 64 <= valid {
            // SAFETY: `dst` is writable for `valid >= k + 64` values, and
            // `COPY` holds as the caller guarantees
            unsafe { compact_word::<T, O, COPY>(w, rows, dst.add(k), &f) }
        } else {
            // SAFETY: `k` counts the set bits before `w`, so `k` plus those
            // of `w` is at most `valid`
            unsafe { compact_exact(w, rows, dst.add(k), &f) }
        };
    }

    // SAFETY: as above, for the last bits
    k += unsafe { compact_exact(chunks.remainder_bits(), tail, dst.add(k), &f) };
    debug_assert_eq!(k, valid);
}

/// Writes `f(v)` to `dst`, in order, for each value `v` of `rows` whose bit
/// is set in `w`, and nothing else, and returns how many it wrote.
///
/// # Safety
///
/// `dst` is writable, unaligned, for `w.count_ones()` values.
#[inline(always)]
unsafe fn compact_exact<T: Copy, O: Copy>(
    w: u64,
    rows: &[T],
    dst: *mut O,
    f: &impl Fn(T) -> O,
) -> usize {
    let (mut m, mut k) = (w, 0);
    while m != 0 {
        let j = m.trailing_zeros() as usize;
        // SAFETY: `k` counts the set bits of `w` below `m`'s lowest
        unsafe { dst.add(k).write_unaligned(f(rows[j])) };
        k += 1;
        m &= m - 1;
    }
    k
}

/// Writes `f(v)` for each value `v` of `rows` whose bit is set in `w` to
/// `dst` in order, and returns how many it wrote. It may also write values
/// past those, but no more than 64 values in all.
///
/// # Safety
///
/// `dst` is writable, unaligned, for 64 values. With `COPY`, the bytes of
/// `f(v)` are those of `v`.
#[inline(always)]
unsafe fn compact_word<T: Copy, O: Copy, const COPY: bool>(
    w: u64,
    rows: &[T; 64],
    dst: *mut O,
    f: &impl Fn(T) -> O,
) -> usize {
    if w == u64::MAX {
        for (j, &v) in rows.iter().enumerate() {
            // SAFETY: `j < 64`
            unsafe { dst.add(j).write_unaligned(f(v)) };
        }
        return 64;
    }

    let n = w.count_ones();
    if n <= SPARSE_WORD {
        // SAFETY: `n <= 64`
        return unsafe { compact_exact(w, rows, dst, f) };
    }

    // A shuffle per 4 values beats the table below for 4-byte values, but
    // not for 8-byte ones
    #[cfg(target_arch = "aarch64")]
    if COPY && size_of::<T>() == 4 && size_of::<O>() == 4 {
        // SAFETY: `rows` and the 64 values at `dst` are 256 bytes, and the
        // bytes of `f(v)` are those of `v`
        return unsafe { neon::compact_word_4(w, rows.as_ptr().cast(), dst.cast()) };
    }

    // Each byte writes 8 values, the selected ones first, which the next byte
    // overwrites from the end of the selected ones on.
    let mut k = 0;
    for (&b, eight) in w.to_le_bytes().iter().zip(rows.as_chunks::<8>().0) {
        let at = SET_BITS[b as usize];
        for j in 0..8 {
            let i = (at >> (8 * j)) as usize & 7;
            // SAFETY: `k` is at most the position of `eight[0]` in `rows`
            unsafe { dst.add(k + j).write_unaligned(f(eight[i])) };
        }
        k += b.count_ones() as usize;
    }

    n as usize
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};

    /// One `tbl` index vector per row of a table.
    #[repr(C, align(16))]
    struct Shuffles([[u8; 16]; 16]);

    /// For each 4-bit mask, the byte indices that move the 4-byte lanes it
    /// selects to the front of a vector, in order.
    static LANES: Shuffles = {
        let mut table = [[0u8; 16]; 16];
        let mut m = 0;
        while m < 16 {
            let (mut k, mut lane) = (0, 0);
            while lane < 4 {
                if m & (1 << lane) != 0 {
                    let mut b = 0;
                    while b < 4 {
                        table[m][4 * k + b] = (4 * lane + b) as u8;
                        b += 1;
                    }
                    k += 1;
                }
                lane += 1;
            }
            m += 1;
        }
        Shuffles(table)
    };

    /// The number of set bits of each 4-bit value, as 4-bit fields.
    const NIBBLE_ONES: u64 = 0x4332_3221_3221_2110;

    /// Copies the 4-byte values at `src` whose bit is set in `w` to `dst` in
    /// order, and returns how many it copied. It may also write bytes past
    /// those, but no more than 256 bytes in all.
    ///
    /// # Safety
    ///
    /// `src` is readable and `dst` writable for 256 bytes.
    #[inline(always)]
    pub(super) unsafe fn compact_word_4(w: u64, src: *const u8, dst: *mut u8) -> usize {
        let mut k = 0;
        for i in 0..16 {
            let m = (w >> (4 * i)) as usize & 15;
            // SAFETY: NEON is part of the aarch64 baseline; the 16 bytes read
            // are values `4 * i..4 * i + 4`, and the 16 written start at value
            // `k <= 4 * i`, so both lie within the 256 bytes
            unsafe {
                let v = vld1q_u8(src.add(16 * i));
                let lanes = vld1q_u8(LANES.0[m].as_ptr());
                vst1q_u8(dst.add(4 * k), vqtbl1q_u8(v, lanes));
            }
            k += (NIBBLE_ONES >> (4 * m)) as usize & 15;
        }
        k
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rand::prelude::*;

    /// Validity bits whose 64-row words, from bit `shift` on, have random
    /// numbers of valid rows around the boundaries between the kernels.
    pub(crate) fn mixed_validity(rng: &mut StdRng, n: usize, shift: usize) -> Vec<bool> {
        let mut valid = vec![false; n];
        for word in valid[shift.min(n)..].chunks_mut(64) {
            let len = word.len();
            let ones = match rng.random_range(0..8) {
                0 => 0,
                1 => len,
                2 => (SPARSE_WORD as usize).min(len),
                3 => (SPARSE_WORD as usize + 1).min(len),
                4 => len.saturating_sub(1),
                5 => rng.random_range(0..=len),
                _ => {
                    let density = [0.05, 0.25, 0.5, 0.75, 0.9, 0.97][rng.random_range(0..6)];
                    (0..len).filter(|_| rng.random_bool(density)).count()
                }
            };
            word[..ones].fill(true);
            word.shuffle(rng);
        }
        for v in &mut valid[..shift.min(n)] {
            *v = rng.random_bool(0.5);
        }
        valid
    }

    #[test]
    fn valid_runs_matches_bits() {
        let nulls = NullBuffer::from(vec![
            true, true, false, true, false, false, true, true, true,
        ]);

        let runs: Vec<_> = valid_runs(Some(&nulls), 1, 7).collect();
        assert_eq!(runs, vec![(0, 1), (2, 3), (5, 7)]);
    }

    #[test]
    fn plan_matches_reference() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..3000 {
            let n = rng.random_range(0..80);
            let density = [0.0, 0.3, 0.9, 1.0][rng.random_range(0..4)];
            let valid: Vec<bool> = (0..n).map(|_| !rng.random_bool(density)).collect();
            let nulls = NullBuffer::from(valid.clone());
            let offset = rng.random_range(0..=n);
            let rows = rng.random_range(0..=n - offset);
            let max_values = rng.random_range(0..50);
            let (mut r, mut v) = (0, 0);

            for &is_valid in &valid[offset..offset + rows] {
                if is_valid {
                    if v == max_values {
                        break;
                    }
                    v += 1;
                }

                r += 1;
            }

            assert_eq!(
                prefix_with_values(Some(&nulls), offset, rows, max_values),
                (r, v)
            );

            if !valid.contains(&false) {
                assert_eq!(prefix_with_values(None, offset, rows, max_values), (r, v));
            }
        }
    }

    fn check_compaction<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..400 {
            let n = rng.random_range(0..400);
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let nulls = NullBuffer::from(valid.clone());
            let offset = match rng.random_bool(0.5) {
                true => shift.min(n),
                false => rng.random_range(0..=n),
            };
            let len = rng.random_range(0..=n - offset);
            let expected: Vec<[u8; N]> = (offset..offset + len)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();

            // Room for exactly the valid values, which must not grow
            let mut got = Vec::with_capacity(1 + expected.len());
            got.push([7u8; N]);
            let capacity = got.capacity();
            compact_into(
                &values[offset..offset + len],
                Some((&nulls, offset)),
                &mut got,
                |v| v,
            );
            assert_eq!(got.capacity(), capacity);
            assert_eq!(got[0], [7u8; N]);
            assert_eq!(&got[1..], expected);
        }
    }

    #[test]
    fn compaction_matches_reference() {
        check_compaction::<1>(1);
        check_compaction::<2>(2);
        check_compaction::<4>(4);
        check_compaction::<8>(8);
        check_compaction::<9>(9);
        check_compaction::<12>(12);
        check_compaction::<16>(16);
        check_compaction::<32>(32);
    }

    #[test]
    fn compaction_converts() {
        let values: Vec<i64> = (0..200).collect();
        let nulls = NullBuffer::from((0..200).map(|i| i % 3 != 0).collect::<Vec<_>>());
        let expected: Vec<i32> = (1i32..150).filter(|i| i % 3 != 0).collect();

        let mut got = Vec::new();
        compact_into(&values[1..150], Some((&nulls, 1)), &mut got, |v| v as i32);
        assert_eq!(got, expected);

        let mut unmasked = Vec::new();
        compact_into(&values[1..150], None, &mut unmasked, |v| v as i32);
        assert_eq!(unmasked, (1i32..150).collect::<Vec<_>>());
    }
}
