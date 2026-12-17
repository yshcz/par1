//! Compact in-place heapsort helpers for cold planning, schema, and
//! predicate-compilation slices.
//!
//! Routing cold sorts through a single non-generic `O(n log n)` heapsort
//! avoids monomorphizing `core::slice::sort` across dozens of element types
//! and comparator closures.

fn sift_down_with(mut root: usize, end: usize, op: &mut dyn FnMut(usize, usize, bool) -> bool) {
    loop {
        let mut child = root * 2 + 1;
        if child >= end {
            break;
        }
        if child + 1 < end && op(child, child + 1, false) {
            child += 1;
        }
        if !op(root, child, false) {
            break;
        }
        op(root, child, true);
        root = child;
    }
}

#[inline(never)]
fn heapsort_with(len: usize, op: &mut dyn FnMut(usize, usize, bool) -> bool) {
    if len < 2 {
        return;
    }
    for start in (0..len / 2).rev() {
        sift_down_with(start, len, op);
    }
    for end in (1..len).rev() {
        op(0, end, true);
        sift_down_with(0, end, op);
    }
}

/// Sorts the conceptual sequence `0..len` in place using `is_less(i, j)` and
/// `swap(i, j)`.
///
/// Always `O(n log n)` worst case with `O(1)` auxiliary space. Never calls
/// `is_less` or `swap` simultaneously, and always passes distinct indices
/// strictly below `len`.
#[inline]
pub fn heapsort_raw(
    len: usize,
    is_less: &mut dyn FnMut(usize, usize) -> bool,
    swap: &mut dyn FnMut(usize, usize),
) {
    heapsort_with(len, &mut |i, j, do_swap| {
        if do_swap {
            swap(i, j);
            false
        } else {
            is_less(i, j)
        }
    });
}

/// Sorts `slice` in ascending order according to the strict weak ordering
/// `is_less`.
#[inline]
pub fn sort_by<T>(slice: &mut [T], mut is_less: impl FnMut(&T, &T) -> bool) {
    heapsort_with(slice.len(), &mut |i, j, do_swap| {
        if do_swap {
            slice.swap(i, j);
            false
        } else {
            is_less(&slice[i], &slice[j])
        }
    });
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
