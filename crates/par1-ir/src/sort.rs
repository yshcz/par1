//! Compact in-place heapsort helpers for cold planning, schema, and
//! predicate-compilation slices.
//!
//! Routing cold sorts through a single non-generic `O(n log n)` heapsort
//! avoids monomorphizing `core::slice::sort` across dozens of element types
//! and comparator closures.

fn sift_down_raw(
    mut root: usize,
    end: usize,
    is_less: &mut dyn FnMut(usize, usize) -> bool,
    swap: &mut dyn FnMut(usize, usize),
) {
    loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && is_less(child, child + 1) {
            child += 1;
        }
        if !is_less(root, child) {
            break;
        }
        swap(root, child);
        root = child;
    }
}

/// Sorts the conceptual sequence `0..len` in place using `is_less(i, j)` and
/// `swap(i, j)`.
///
/// Always `O(n log n)` worst case with `O(1)` auxiliary space. Never calls
/// `is_less` or `swap` simultaneously, and always passes distinct indices
/// strictly below `len`.
#[inline(never)]
pub fn heapsort_raw(
    len: usize,
    is_less: &mut dyn FnMut(usize, usize) -> bool,
    swap: &mut dyn FnMut(usize, usize),
) {
    if len < 2 {
        return;
    }
    for start in (0..len / 2).rev() {
        sift_down_raw(start, len, is_less, swap);
    }
    for end in (1..len).rev() {
        swap(0, end);
        sift_down_raw(0, end, is_less, swap);
    }
}

/// Sorts `slice` in ascending order according to the strict weak ordering
/// `is_less`.
#[inline]
pub fn sort_by<T>(slice: &mut [T], mut is_less: impl FnMut(&T, &T) -> bool) {
    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    heapsort_raw(
        len,
        &mut |i, j| {
            // SAFETY: `heapsort_raw` passes distinct indices `< len`, and `swap`
            // is never active concurrently with `is_less`.
            unsafe { is_less(&*ptr.add(i), &*ptr.add(j)) }
        },
        &mut |i, j| {
            // SAFETY: `heapsort_raw` passes distinct indices `< len` within `slice`.
            unsafe { std::ptr::swap(ptr.add(i), ptr.add(j)) }
        },
    );
}

/// Sorts `slice` in ascending order according to [`Ord`].
#[inline]
pub fn sort<T: Ord>(slice: &mut [T]) {
    sort_by(slice, |a, b| a < b);
}

/// Non-generic ascending sort for `usize` slices.
#[inline(never)]
pub fn sort_usize(slice: &mut [usize]) {
    heapsort_inline(slice, |a, b| a < b);
}

/// Non-generic ascending sort for `u64` slices.
#[inline(never)]
pub fn sort_u64(slice: &mut [u64]) {
    heapsort_inline(slice, |a, b| a < b);
}

/// Non-generic ascending sort for `(u32, u32)` pairs keyed by their first element.
#[inline(never)]
pub fn sort_u32_pairs_by_first(slice: &mut [(u32, u32)]) {
    heapsort_inline(slice, |a, b| a.0 < b.0);
}

fn heapsort_inline<T>(slice: &mut [T], is_less: impl Fn(&T, &T) -> bool) {
    let len = slice.len();
    if len < 2 {
        return;
    }
    let sift = |slice: &mut [T], mut root: usize, end: usize| loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && is_less(&slice[child], &slice[child + 1]) {
            child += 1;
        }
        if !is_less(&slice[root], &slice[child]) {
            break;
        }
        slice.swap(root, child);
        root = child;
    };
    for start in (0..len / 2).rev() {
        sift(slice, start, len);
    }
    for end in (1..len).rev() {
        slice.swap(0, end);
        sift(slice, 0, end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_various_sizes_and_duplicates() {
        for n in [0usize, 1, 2, 3, 4, 7, 15, 32, 65] {
            let mut v: Vec<usize> = (0..n).map(|i| (i * 37 + 13) % (n.max(1) / 2 + 1)).collect();
            let mut want = v.clone();
            want.sort_unstable();
            sort_usize(&mut v);
            assert_eq!(v, want);

            let mut strings: Vec<String> = want.iter().rev().map(ToString::to_string).collect();
            let mut want_s = strings.clone();
            want_s.sort();
            sort(&mut strings);
            assert_eq!(strings, want_s);
        }
    }
}
