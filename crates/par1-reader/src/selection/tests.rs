use arrow_buffer::BooleanBuffer;

use super::*;

/// A deterministic random number generator for the model checks.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A mask with runs, so that long runs and single rows both come up.
    fn mask(&mut self, max_len: usize) -> Vec<bool> {
        let len = self.below(max_len + 1);
        let mut out = Vec::with_capacity(len);
        let density = self.below(101);
        while out.len() < len {
            let longest = if self.below(2) == 0 { 3 } else { 40 };
            let run = 1 + self.below(longest);
            let value = self.below(100) < density;
            out.extend(std::iter::repeat_n(value, run.min(len - out.len())));
        }
        out
    }
}

fn bools(s: &RowSelection) -> Vec<bool> {
    let bitmap = s.to_mask();
    let mask = bitmap.mask();
    (0..mask.len()).map(|i| mask.is_valid(i)).collect()
}

fn from_bools(mask: &[bool]) -> RowSelection {
    let mut builder = BitBuilder::new(mask.len());
    builder.append_slice(mask);
    RowSelection::from_mask(builder.finish_bit_buf().mask())
}

#[test]
fn native_masks_keep_bit_window_and_selection_ranks() {
    let mut builder = BitBuilder::new(140);
    builder.append_n(67, true);
    builder.append_slice(&(0..65).map(|i| i % 32 == 0).collect::<Vec<_>>());
    builder.append_n(8, true);
    let bitmap = builder.finish_bit_buf().into_slice(67, 65).unwrap();
    let selection = RowSelection::from_mask(bitmap.mask());
    assert_eq!(selection.selected_rows(), 3);
    assert_eq!(selection.to_mask().mask().known_valid_count(), Some(3));
    assert_eq!(
        RowSelection::from_mask(selection.to_mask().mask()),
        selection
    );

    let mut window = WindowSelection::All(65);
    window.and_mask(bitmap.mask());
    let mut relative = BitBuilder::new(8);
    relative.append_slice(&[true, true, false, true, true]);
    let relative = relative.finish_bit_buf().into_slice(1, 3).unwrap();
    window.and_relative(relative.mask());
    assert!(window.selected_indices().eq([0, 64]));
    let packed = window.to_mask();
    assert_eq!(packed.len(), 65);
    assert_eq!(packed.count_set(), 2);
    assert_eq!(RowSelection::from_mask(packed.mask()).selected_rows(), 2);
}

/// The invariants of the representation, and its counts against `model`.
fn check(s: &RowSelection, model: &[bool]) {
    match s.repr() {
        SelectionRepr::All(len) => assert!(*len > 0 && *len == model.len()),
        SelectionRepr::None(len) => assert_eq!(*len, model.len()),
        SelectionRepr::Range { len, rows } => {
            assert_eq!(*len, model.len());
            assert!(rows.start < rows.end && rows.end <= *len);
            assert!(!(rows.start == 0 && rows.end == *len));
        }
        SelectionRepr::Ranges { len, rows } => {
            assert_eq!(*len, model.len());
            assert!(rows.len() >= 2);
            assert!(rows.iter().all(|r| r.start < r.end && r.end <= *len));
            assert!(rows.windows(2).all(|w| w[0].end < w[1].start));
        }
        SelectionRepr::Bitmap(buf) => {
            assert!(!buf.is_empty());
            assert_eq!(buf.len(), model.len());
        }
    }
    assert_eq!(bools(s), model);
    assert_eq!(s.total_rows(), model.len());
    let selected = model.iter().filter(|&&b| b).count();
    assert_eq!(s.selected_rows(), selected);
    assert_eq!(s.selects_none(), selected == 0);
    assert_eq!(s.selects_all(), selected == model.len());
    assert_eq!(s.to_mask().mask().known_valid_count(), Some(selected));
    assert_eq!(canonical_ranges_selection(model), *s);
}

fn padded(mask: &[bool], len: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    out.resize(len, false);
    out
}

#[test]
fn basics() {
    check(&RowSelection::all(5), &[true; 5]);
    check(&RowSelection::all(0), &[]);
    check(&RowSelection::none(5), &[false; 5]);
    check(&RowSelection::none(0), &[]);
    assert_eq!(RowSelection::all(0), RowSelection::none(0));
    assert_eq!(RowSelection::default(), RowSelection::none(0));
    assert!(RowSelection::none(0).selects_all() && RowSelection::none(0).selects_none());
    assert!(RowSelection::none(3).selects_none() && !RowSelection::none(3).selects_all());
    assert!(RowSelection::all(3).selects_all() && !RowSelection::all(3).selects_none());
    let s = RowSelection::from_range(6, 3..6);
    check(&s, &[false, false, false, true, true, true]);
    let r = RowSelection::from_ranges(10, [7..20, 1..3, 2..4, 9..9, 12..15]);
    check(
        &r,
        &[
            false, true, true, true, false, false, false, true, true, true,
        ],
    );
    let (start, end) = (5, 2);
    check(
        &RowSelection::from_ranges(3, vec![start..end, 1..1]),
        &[false; 3],
    );
}

#[test]
fn large_usize_max_ranges_do_not_overflow() {
    let s = RowSelection::from_range(usize::MAX, (usize::MAX - 1)..usize::MAX);
    assert_eq!((s.total_rows(), s.selected_rows()), (usize::MAX, 1));
    let u = s.union(&RowSelection::all(usize::MAX));
    assert!(u.selects_all());
    assert_eq!(s.and_then(&RowSelection::all(3)), s);
    assert_eq!(s.slice(usize::MAX - 1, 10).selected_rows(), 1);
}

#[test]
fn model_check() {
    let mut rng = Rng(7);
    for _ in 0..3000 {
        let a = rng.mask(120);
        let b = rng.mask(120);
        let sa = from_bools(&a);
        let sb = from_bools(&b);
        check(&sa, &a);
        check(&sb, &b);

        let len = a.len().max(b.len());
        let (pa, pb) = (padded(&a, len), padded(&b, len));
        let and: Vec<bool> = pa.iter().zip(&pb).map(|(x, y)| *x && *y).collect();
        let or: Vec<bool> = pa.iter().zip(&pb).map(|(x, y)| *x || *y).collect();
        check(&sa.intersect(&sb), &and);
        check(&sa.union(&sb), &or);
        assert_eq!(sa.intersect(&sb), sb.intersect(&sa));
        assert_eq!(sa.union(&sb), sb.union(&sa));

        // `relative` over the selected rows of `a`, of a random length.
        let relative = rng.mask(sa.selected_rows() + 10);
        let mut rel = relative.iter();
        let then: Vec<bool> = a
            .iter()
            .map(|&x| x && rel.next().copied().unwrap_or(false))
            .collect();
        check(&sa.and_then(&from_bools(&relative)), &then);
        check(&sa.and_then(&RowSelection::all(sa.selected_rows())), &a);

        let offset = rng.below(a.len() + 5);
        let n = rng.below(a.len() + 5);
        let start = offset.min(a.len());
        let end = offset.saturating_add(n).min(a.len());
        check(&sa.slice(offset, n), &a[start..end]);

        let total = rng.below(130);
        let ranges: Vec<Range<usize>> = (0..rng.below(6))
            .map(|_| {
                let s = rng.below(140);
                s..s + rng.below(40)
            })
            .collect();
        let model: Vec<bool> = (0..total)
            .map(|i| ranges.iter().any(|r| r.contains(&i)))
            .collect();
        let s = RowSelection::from_ranges(total, ranges);
        check(&s, &model);
        assert_eq!(s, from_bools(&model), "semantic equality across variants");
    }
}

/// Checks every invariant of a `WindowSelection` against a boolean slice model.
fn check_window(w: &WindowSelection, model: &[bool]) {
    let selected = model.iter().filter(|&&b| b).count();
    assert_eq!(w.len(), model.len());
    assert_eq!(w.selected_count(), selected);
    assert_eq!(w.is_empty(), selected == 0);
    assert_eq!(w.is_all(), selected == model.len());

    // Canonical variant invariants.
    match w {
        WindowSelection::All(n) => {
            assert_eq!(*n, model.len());
            assert_eq!(selected, model.len());
        }
        WindowSelection::None(n) => {
            assert_eq!(*n, model.len());
            assert_eq!(selected, 0);
        }
        WindowSelection::Mask {
            words,
            len,
            selected: sel,
            first_set,
            last_set,
        } => {
            assert_eq!(*len, model.len());
            assert_eq!(*sel, selected);
            assert!(*sel > 0 && *sel < *len);
            assert_eq!(*first_set, model.iter().position(|&b| b).unwrap());
            assert_eq!(*last_set, model.iter().rposition(|&b| b).unwrap());
            assert_eq!(words.len(), len.div_ceil(64));
            if !len.is_multiple_of(64) {
                let tail_mask = (1u64 << (len % 64)) - 1;
                assert_eq!(
                    words[words.len() - 1] & !tail_mask,
                    0,
                    "padding bits must be zero"
                );
            }
            let pop: usize = words.iter().map(|x| x.count_ones() as usize).sum();
            assert_eq!(pop, *sel);
        }
    }

    // BooleanBuffer round-trip.
    let buf = w.to_boolean_buffer();
    assert_eq!(buf.iter().collect::<Vec<_>>(), model);

    // Selected indices (ExactSizeIterator).
    let expected_indices: Vec<usize> = model
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let idx_iter = w.selected_indices();
    assert_eq!(idx_iter.len(), selected);
    let actual_indices: Vec<usize> = idx_iter.collect();
    assert_eq!(actual_indices, expected_indices);

    // Contiguous selected runs and avg_run_len.
    let mut expected_runs = Vec::new();
    let mut i = 0;
    while i < model.len() {
        if model[i] {
            let start = i;
            while i < model.len() && model[i] {
                i += 1;
            }
            expected_runs.push(start..i);
        } else {
            i += 1;
        }
    }
    let actual_runs: Vec<Range<usize>> = w.iter_runs().collect();
    assert_eq!(actual_runs, expected_runs);
    let expected_avg = if selected == 0 {
        0.0
    } else {
        selected as f64 / expected_runs.len() as f64
    };
    assert!((w.avg_run_len() - expected_avg).abs() < 1e-12);
}

/// Builds a `BooleanBuffer` with a non-zero bit offset to exercise unaligned
/// `bit_chunks()` paths.
fn offset_bool_buf(bits: &[bool], bit_offset: usize) -> BooleanBuffer {
    let mut padded = vec![true; bit_offset];
    padded.extend_from_slice(bits);
    padded.extend_from_slice(&[true; 7]);
    BooleanBuffer::from(padded).slice(bit_offset, bits.len())
}

#[test]
fn slice_selected_basics_and_model() {
    // Empty selection.
    check(&RowSelection::none(0).slice_selected(0, 10), &[]);
    check(&RowSelection::none(10).slice_selected(0, 5), &[false; 10]);

    // Multi-run RG-local coordinate preservation.
    // Selected indices: 1, 2, 5, 6, 7, 9
    let sel = RowSelection::from_ranges(10, [1..3, 5..8, 9..10]);
    check(&sel.slice_selected(0, 0), &[false; 10]);
    check(&sel.slice_selected(6, 10), &[false; 10]);
    check(
        &sel.slice_selected(0, 6),
        &[
            false, true, true, false, false, true, true, true, false, true,
        ],
    );
    // Skip first 1 selected (row 1), take 3 selected (rows 2, 5, 6).
    check(
        &sel.slice_selected(1, 3),
        &[
            false, false, true, false, false, true, true, false, false, false,
        ],
    );
    // Skip 4 selected (rows 1, 2, 5, 6), take 10 (keeps rows 7, 9).
    check(
        &sel.slice_selected(4, 10),
        &[
            false, false, false, false, false, false, false, true, false, true,
        ],
    );

    let mut rng = Rng(101);
    for _ in 0..1000 {
        let model = rng.mask(140);
        let s = from_bools(&model);
        let skip = rng.below(s.selected_rows() + 5);
        let take = rng.below(s.selected_rows() + 5);
        let mut seen = 0usize;
        let expected: Vec<bool> = model
            .iter()
            .map(|&b| {
                if !b {
                    return false;
                }
                let ord = seen;
                seen += 1;
                ord >= skip && ord < skip.saturating_add(take)
            })
            .collect();
        check(&s.slice_selected(skip, take), &expected);
    }
}

#[test]
fn from_page_mask_basics_and_model() {
    // Standard contiguous pages.
    let pages = [(0, 4), (4, 3), (7, 0), (7, 5)];
    check(
        &RowSelection::from_page_mask(12, &pages, &[true, false, false, true]),
        &[
            true, true, true, true, false, false, false, true, true, true, true, true,
        ],
    );
    // All kept merges to All.
    let all = RowSelection::from_page_mask(12, &pages, &[true, true, true, true]);
    check(&all, &[true; 12]);
    assert!(matches!(all.repr(), SelectionRepr::All(12)));
    // All dropped merges to a single skip run.
    let none = RowSelection::from_page_mask(12, &pages, &[false, false, false, false]);
    check(&none, &[false; 12]);
    // Gaps and past-end clamping.
    check(
        &RowSelection::from_page_mask(10, &[(2, 3), (8, 5)], &[true, true]),
        &[
            false, false, true, true, true, false, false, false, true, true,
        ],
    );
    // Unsorted / overlapping defensive fallback.
    check(
        &RowSelection::from_page_mask(10, &[(6, 3), (1, 4), (3, 4)], &[true, true, true]),
        &[false, true, true, true, true, true, true, true, true, false],
    );
    // Zero total rows.
    check(&RowSelection::from_page_mask(0, &[(0, 5)], &[true]), &[]);

    let mut rng = Rng(202);
    for _ in 0..500 {
        let total = rng.below(150);
        let n_pages = rng.below(10);
        let mut ranges = Vec::with_capacity(n_pages);
        let mut keep = Vec::with_capacity(n_pages);
        let mut cur = 0usize;
        let ordered = rng.below(4) != 0;
        for _ in 0..n_pages {
            let first = if ordered {
                cur += rng.below(5);
                cur
            } else {
                rng.below(total + 10)
            };
            let count = rng.below(25);
            if ordered {
                cur = first + count;
            }
            ranges.push((first, count));
            keep.push(rng.below(2) == 0);
        }
        let expected: Vec<bool> = (0..total)
            .map(|row| {
                ranges
                    .iter()
                    .zip(&keep)
                    .any(|(&(f, c), &k)| k && row >= f && row < f.saturating_add(c))
            })
            .collect();
        check(
            &RowSelection::from_page_mask(total, &ranges, &keep),
            &expected,
        );
    }
}

/// `(orig_row_cursor, selected_ordinal)` of `cur`, derived from what it
/// has left of `sel`.
fn coords(cur: &SelectionCursor, sel: &RowSelection) -> (usize, usize) {
    (
        sel.total_rows() - cur.remaining_rows(),
        sel.selected_rows() - cur.remaining_selected(),
    )
}

#[test]
fn window_append_matches_concatenated_models() {
    let window = |bits: &[bool]| WindowSelection::from_boolean_buffer(&BooleanBuffer::from(bits));
    let mut rng = Rng(911);
    for _ in 0..2000 {
        let head = rng.mask(200);
        let tail = rng.mask(200);
        let mut joined = window(&head);
        joined.append(&window(&tail));
        let model = [head.as_slice(), tail.as_slice()].concat();
        check_window(&joined, &model);
        assert_eq!(joined, window(&model), "one representation per selection");
    }
    // Word boundaries on both sides, and uniform halves
    for head_len in [0, 1, 63, 64, 65, 128] {
        for tail_len in [0, 1, 63, 64, 65] {
            for (h, t) in [(true, false), (false, true), (true, true), (false, false)] {
                let head: Vec<bool> = (0..head_len).map(|i| h || i % 3 == 0).collect();
                let tail: Vec<bool> = (0..tail_len).map(|i| t || i % 5 == 1).collect();
                let mut joined = window(&head);
                joined.append(&window(&tail));
                let model = [head.as_slice(), tail.as_slice()].concat();
                check_window(&joined, &model);
                assert_eq!(joined, window(&model));
            }
        }
    }
}

#[test]
fn selection_cursor_windows_and_coordinates() {
    // Empty selection.
    let empty = RowSelection::none(0);
    let mut cur = SelectionCursor::new(empty.clone());
    assert!(cur.is_finished());
    assert_eq!(coords(&cur, &empty), (0, 0));
    assert_eq!(cur.remaining_rows(), 0);
    assert_eq!(cur.take_window(64), WindowSelection::None(0));

    // Uniform all-selected and all-skipped use zero-alloc All/None variants.
    let all = RowSelection::all(130);
    let mut cur = SelectionCursor::new(all.clone());
    assert_eq!(cur.take_window(64), WindowSelection::All(64));
    assert_eq!(coords(&cur, &all), (64, 64));
    assert_eq!(cur.take_window(65), WindowSelection::All(65));
    assert_eq!(coords(&cur, &all), (129, 129));
    assert_eq!(cur.take_window(64), WindowSelection::All(1));
    assert!(cur.is_finished());
    assert_eq!(cur.take_window(10), WindowSelection::None(0));

    let none = RowSelection::none(70);
    let mut cur = SelectionCursor::new(none.clone());
    assert_eq!(cur.take_window(63), WindowSelection::None(63));
    assert_eq!(coords(&cur, &none), (63, 0));
    assert_eq!(cur.take_window(64), WindowSelection::None(7));
    assert!(cur.is_finished());

    // Randomized model check across edge window sizes.
    let mut rng = Rng(303);
    for _ in 0..400 {
        let model = rng.mask(260);
        let sel = from_bools(&model);
        let mut cur = SelectionCursor::new(sel.clone());
        let mut rebuilt = Vec::with_capacity(model.len());
        let mut expected_orig = 0usize;
        let mut expected_ord = 0usize;
        while !cur.is_finished() {
            let win_size = match rng.below(8) {
                0 => 0,
                1 => 1,
                2 => 63,
                3 => 64,
                4 => 65,
                5 => 128,
                _ => 1 + rng.below(90),
            };
            assert_eq!(cur.next_row_selected(), model[expected_orig]);
            let w = cur.take_window(win_size);
            let expected_len = win_size.min(model.len() - expected_orig);
            let slice = &model[expected_orig..expected_orig + expected_len];
            check_window(&w, slice);
            expected_orig += expected_len;
            expected_ord += slice.iter().filter(|&&b| b).count();
            assert_eq!(coords(&cur, &sel), (expected_orig, expected_ord));
            assert_eq!(cur.remaining_rows(), model.len() - expected_orig);
            rebuilt.extend(w.to_boolean_buffer().iter());
        }
        assert_eq!(rebuilt, model);
        assert_eq!(cur.remaining_selected(), 0);
    }
}

#[test]
fn window_selection_edge_lengths_and_avg_run_len() {
    for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 4096] {
        // All-true and all-false.
        let all_model = vec![true; len];
        let all_w =
            WindowSelection::from_boolean_buffer(&BooleanBuffer::from(all_model.as_slice()));
        check_window(&all_w, &all_model);
        if len == 0 {
            assert_eq!(all_w, WindowSelection::None(0));
            assert_eq!(all_w.avg_run_len(), 0.0);
        } else {
            assert_eq!(all_w, WindowSelection::All(len));
            assert_eq!(all_w.avg_run_len(), len as f64);
        }

        let none_model = vec![false; len];
        let none_w =
            WindowSelection::from_boolean_buffer(&BooleanBuffer::from(none_model.as_slice()));
        check_window(&none_w, &none_model);
        assert_eq!(none_w, WindowSelection::None(len));
        assert_eq!(none_w.avg_run_len(), 0.0);

        if len >= 2 {
            // Alternating 1010... -> avg_run_len == 1.0 (scattered).
            let alt: Vec<bool> = (0..len).map(|i| i % 2 == 0).collect();
            let w_alt = WindowSelection::from_boolean_buffer(&offset_bool_buf(&alt, 5));
            check_window(&w_alt, &alt);
            assert!((w_alt.avg_run_len() - 1.0).abs() < 1e-12);

            // Single run crossing word boundaries when len >= 128.
            let start = len / 4;
            let end = (len * 3) / 4;
            if start < end {
                let mut clustered = vec![false; len];
                clustered[start..end].fill(true);
                let w_clu = WindowSelection::from_boolean_buffer(&offset_bool_buf(&clustered, 3));
                check_window(&w_clu, &clustered);
                assert!((w_clu.avg_run_len() - (end - start) as f64).abs() < 1e-12);
            }
        }
    }

    // Explicit clustered vs scattered threshold check on 4096 rows.
    let mut sparse_singletons = vec![false; 4096];
    for i in (0..4096).step_by(100) {
        sparse_singletons[i] = true;
    }
    let w_sparse = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(sparse_singletons));
    assert!((w_sparse.avg_run_len() - 1.0).abs() < 1e-12);
    assert!(w_sparse.avg_run_len() < 32.0);

    let mut clustered_runs = vec![false; 4096];
    clustered_runs[30..94].fill(true); // 64 rows across word 0..1 boundary
    clustered_runs[2000..2064].fill(true); // 64 rows across word 31..32 boundary
    let w_clustered =
        WindowSelection::from_boolean_buffer(&BooleanBuffer::from(clustered_runs.as_slice()));
    check_window(&w_clustered, &clustered_runs);
    assert!((w_clustered.avg_run_len() - 64.0).abs() < 1e-12);
    assert!(w_clustered.avg_run_len() >= 32.0);
}

#[test]
fn window_selection_and_mask_and_relative_and_slice_model() {
    let mut rng = Rng(404);
    let edge_lens = [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 257];
    for case in 0..600 {
        let len = if case < edge_lens.len() * 10 {
            edge_lens[case % edge_lens.len()]
        } else {
            rng.below(200)
        };
        let mut base = Vec::with_capacity(len);
        let density = match rng.below(5) {
            0 => 0,
            1 => 100,
            _ => 1 + rng.below(99),
        };
        while base.len() < len {
            let run = 1 + rng.below(35);
            let val = rng.below(100) < density;
            base.extend(std::iter::repeat_n(val, run.min(len - base.len())));
        }
        let bit_off = rng.below(13);
        let w = WindowSelection::from_boolean_buffer(&offset_bool_buf(&base, bit_off));
        check_window(&w, &base);

        // and_mask with an unaligned BooleanBuffer.
        let m: Vec<bool> = (0..len).map(|_| rng.below(2) == 0).collect();
        let mut w_and = w.clone();
        let mask = offset_bool_buf(&m, rng.below(13));
        w_and.and_mask(BitSlice::try_new(mask.values(), mask.offset(), mask.len()).unwrap());
        let expected_and: Vec<bool> = base.iter().zip(&m).map(|(&a, &b)| a && b).collect();
        check_window(&w_and, &expected_and);

        // and_relative with all-false, all-true, and mixed relative masks.
        let sel_count = w.selected_count();
        let rel_mode = rng.below(4);
        let rel: Vec<bool> = match rel_mode {
            0 => vec![false; sel_count],
            1 => vec![true; sel_count],
            _ => (0..sel_count).map(|_| rng.below(2) == 0).collect(),
        };
        let mut w_rel = w.clone();
        let mask = offset_bool_buf(&rel, rng.below(13));
        w_rel.and_relative(BitSlice::try_new(mask.values(), mask.offset(), mask.len()).unwrap());
        let mut rel_iter = rel.iter().copied();
        let expected_rel: Vec<bool> = base
            .iter()
            .map(|&b| b && rel_iter.next().unwrap_or(false))
            .collect();
        check_window(&w_rel, &expected_rel);

        // slice at edge offsets and lengths.
        for &(off, slen) in &[
            (0, len),
            (0, 0),
            (1, 63),
            (1, 64),
            (63, 2),
            (63, 65),
            (64, 64),
            (len.saturating_sub(1), 5),
            (len + 3, 10),
        ] {
            let start = off.min(len);
            let end = start.saturating_add(slen).min(len);
            check_window(&w.slice(off, slen), &base[start..end]);
            let expected_any = base[start..end].iter().any(|&b| b);
            assert_eq!(
                w.any_selected_in(off..off.saturating_add(slen)),
                expected_any
            );
        }
        assert!(!w.any_selected_in(len..len + 5));
        assert!(!w.any_selected_in(5..5));

        if let Some(mask) = w.as_mask_slice() {
            for &(off, slen) in &[
                (0, len),
                (0, 0),
                (1, 63),
                (1, 64),
                (63, 2),
                (63, 65),
                (64, 64),
                (len.saturating_sub(1), 5),
            ] {
                let sub = mask.subslice(off, slen);
                let expected: Vec<Range<usize>> = w.slice(off, slen).iter_runs().collect();
                let actual: Vec<Range<usize>> = sub.iter_runs().collect();
                assert_eq!(actual, expected, "off={off} slen={slen}");
                assert_eq!(
                    mask.any_in(off, slen),
                    !expected.is_empty(),
                    "any_in off={off} slen={slen}"
                );
                let direct_runs: Vec<Range<usize>> = mask.runs_in(off, slen).collect();
                assert_eq!(direct_runs, expected, "runs_in off={off} slen={slen}");
            }
        }
    }
}

#[test]
fn and_mask_returning_relative_matches_model() {
    let mut rng = Rng(0x5e1e_c7ed);
    for len in [0usize, 1, 7, 63, 64, 65, 128, 131, 200] {
        for init_kind in 0..4 {
            let base: Vec<bool> = match init_kind {
                0 => vec![false; len],
                1 => vec![true; len],
                2 => (0..len).map(|i| i % 7 == 0).collect(),
                _ => (0..len).map(|_| rng.below(3) == 0).collect(),
            };
            for mask_kind in 0..4 {
                let mask_bools: Vec<bool> = match mask_kind {
                    0 => vec![false; len],
                    1 => vec![true; len],
                    2 => base.clone(),
                    _ => (0..len).map(|_| rng.below(2) == 0).collect(),
                };
                let mut bm_builder = BitBuilder::new(len);
                bm_builder.append_slice(&mask_bools);
                let bm = bm_builder.finish_bit_buf();

                let mut base_builder = BitBuilder::new(len);
                base_builder.append_slice(&base);
                let base_bm = base_builder.finish_bit_buf();
                let mut w = WindowSelection::from_mask(base_bm.mask());
                let rel = w.and_mask_returning_relative(bm.mask());

                let expected_win: Vec<bool> = base
                    .iter()
                    .zip(&mask_bools)
                    .map(|(&a, &b)| a && b)
                    .collect();
                let expected_rel: Vec<bool> = base
                    .iter()
                    .zip(&mask_bools)
                    .filter(|&(&a, _)| a)
                    .map(|(_, &b)| b)
                    .collect();
                check_window(&w, &expected_win);
                check_window(&rel, &expected_rel);
            }
        }
    }
}

#[test]
fn mask_slice_last_selected_and_truncate_model() {
    let mut rng = Rng(303);
    for len in [1usize, 2, 7, 63, 64, 65, 127, 128, 129, 257] {
        for _ in 0..40 {
            let mut bits: Vec<bool> = (0..len).map(|_| rng.below(5) == 0).collect();
            if bits.iter().all(|&b| b) {
                bits[0] = false;
            }
            if bits.iter().all(|&b| !b) {
                bits[len / 2] = true;
            }
            let mut b = BitBuilder::new(len);
            b.append_slice(&bits);
            let bm = b.finish_bit_buf();
            let ws = WindowSelection::from_mask(bm.mask());
            let Some(ms) = ws.as_mask_slice() else {
                continue;
            };

            let expected_last = bits.iter().rposition(|&x| x);
            assert_eq!(ms.last_selected_row(), expected_last);

            for _ in 0..10 {
                let off = rng.below(len + 1);
                let sub_len = rng.below(len - off + 5);
                let actual_end = (off + sub_len).min(len);
                let sub_bits = &bits[off..actual_end];
                let exp = sub_bits.iter().rposition(|&x| x);

                let sub = ms.subslice(off, sub_len);
                assert_eq!(sub.last_selected_row(), exp);
                if let Some(last) = exp {
                    let trunc = sub.truncate_unselected_tail(last + 1);
                    assert_eq!(trunc.len(), last + 1);
                    assert_eq!(trunc.selected(), sub.selected());
                    assert_eq!(trunc.last_selected_row(), Some(last));
                }
            }
        }
    }
}

/// Builds an unverified `BitBuf` sliced at `bit_offset` surrounded by dirty
/// `outer_bit` bits outside the logical window.
fn dirty_offset_bit_buf(bits: &[bool], bit_offset: usize, outer_bit: bool) -> BitBuf {
    let suffix = 19usize;
    let mut builder = BitBuilder::new(bit_offset + bits.len() + suffix);
    builder.append_n(bit_offset, outer_bit);
    builder.append_slice(bits);
    builder.append_n(suffix, outer_bit);
    let sliced = builder
        .finish_bit_buf()
        .into_slice(bit_offset, bits.len())
        .unwrap();
    if !bits.is_empty() {
        assert_eq!(sliced.known_set_count(), None);
    }
    sliced
}

/// Converts a boolean model into its canonical non-bitmap `RowSelection`
/// (`All` / `None` / `Range` / `Ranges`).
fn canonical_ranges_selection(model: &[bool]) -> RowSelection {
    let mut ranges = Vec::new();
    let mut i = 0usize;
    while i < model.len() {
        if model[i] {
            let start = i;
            while i < model.len() && model[i] {
                i += 1;
            }
            ranges.push(start..i);
        } else {
            i += 1;
        }
    }
    RowSelection::from_ranges(model.len(), ranges)
}

fn ref_selected_bounds(model: &[bool]) -> Range<usize> {
    let Some(first) = model.iter().position(|&b| b) else {
        return 0..0;
    };
    let last = model.iter().rposition(|&b| b).unwrap();
    first..last + 1
}

fn ref_any_selected_in(model: &[bool], range: Range<usize>) -> bool {
    let s = range.start;
    let e = range.end.min(model.len());
    s < e && model[s..e].iter().any(|&b| b)
}

fn ref_is_remaining_contiguous(model: &[bool], cursor: usize) -> bool {
    let rest = &model[cursor..];
    let rem_sel = rest.iter().filter(|&&b| b).count();
    rem_sel == 0 || rest[..rem_sel].iter().all(|&b| b)
}

fn ref_take_leading_skip(model: &[bool], cursor: usize) -> usize {
    model[cursor..]
        .iter()
        .position(|&b| b)
        .unwrap_or(model.len() - cursor)
}

/// Per-row reference implementation of `take_window_stopping_at` matching the
/// maximal internal zero-run contract.
fn ref_stop_cap(
    model: &[bool],
    cursor: usize,
    max_len: usize,
    min_gap_len: usize,
    mut stop_at_skip: impl FnMut(Range<usize>) -> bool,
) -> usize {
    let cap = max_len.min(model.len() - cursor);
    if cap == 0 {
        return 0;
    }
    let min_gap = min_gap_len.max(1);
    let win_end = cursor + cap;
    let mut i = cursor;
    // Leading skip run starting at pos == 0 is not an internal skip.
    while i < win_end && !model[i] {
        i += 1;
    }
    while i < win_end {
        if model[i] {
            i += 1;
            continue;
        }
        let gap_start = i;
        let mut gap_end = i;
        while gap_end < model.len() && !model[gap_end] {
            gap_end += 1;
        }
        if gap_end - gap_start >= min_gap && stop_at_skip(gap_start..gap_end) {
            return gap_start - cursor;
        }
        i = gap_end;
    }
    cap
}

fn ref_peek_next_selected_range(
    model: &[bool],
    cursor: usize,
    max_len: usize,
    min_gap_len: usize,
    stop_at_skip: impl FnMut(Range<usize>) -> bool,
) -> Option<Range<usize>> {
    if max_len == 0 || cursor >= model.len() {
        return None;
    }
    let lead = ref_take_leading_skip(model, cursor);
    let start = cursor + lead;
    if start >= model.len() {
        return None;
    }
    let eff_cap = ref_stop_cap(model, start, max_len, min_gap_len, stop_at_skip);
    let last_rel = model[start..start + eff_cap].iter().rposition(|&b| b)?;
    Some(start..start + last_rel + 1)
}

#[test]
fn from_bit_buf_lazy_and_bitmap_ops_never_expand_to_ranges() {
    // Unverified bitmap stays `Bitmap` without popcounting; verified 0/len collapse.
    let model = vec![true; 65];
    let unverified = dirty_offset_bit_buf(&model, 7, false);
    let sel = RowSelection::from_bit_buf(unverified);
    assert!(matches!(sel.repr(), SelectionRepr::Bitmap(_)));
    assert!(sel.selects_all());
    assert!(!sel.selects_none());
    assert_eq!(sel, RowSelection::all(65));

    let verified_all = dirty_offset_bit_buf(&model, 7, false).verify();
    assert!(matches!(
        RowSelection::from_bit_buf(verified_all).repr(),
        SelectionRepr::All(65)
    ));
    let verified_none = dirty_offset_bit_buf(&[false; 65], 7, true).verify();
    assert!(matches!(
        RowSelection::from_bit_buf(verified_none).repr(),
        SelectionRepr::None(65)
    ));

    // Alternating bitmap intersected with Range, Ranges, and Bitmap stays Bitmap (never Ranges).
    let alt: Vec<bool> = (0..130).map(|i| i % 2 == 0).collect();
    let bmp = RowSelection::from_bit_buf(dirty_offset_bit_buf(&alt, 63, true));
    assert!(matches!(bmp.repr(), SelectionRepr::Bitmap(_)));

    let r_inter = bmp.intersect(&RowSelection::from_range(130, 10..110));
    assert!(matches!(r_inter.repr(), SelectionRepr::Bitmap(_)));
    assert_eq!(r_inter.total_rows(), 130);

    let rs_inter = bmp.intersect(&RowSelection::from_ranges(130, [5..40, 70..120]));
    assert!(matches!(rs_inter.repr(), SelectionRepr::Bitmap(_)));
    assert_eq!(rs_inter.total_rows(), 130);

    let other_alt: Vec<bool> = (0..130).map(|i| i % 3 == 0).collect();
    let bmp2 = RowSelection::from_bit_buf(dirty_offset_bit_buf(&other_alt, 1, false));
    let bb_inter = bmp.intersect(&bmp2);
    assert!(matches!(bb_inter.repr(), SelectionRepr::Bitmap(_)));
    assert_eq!(bb_inter.total_rows(), 130);

    // Disjoint Bitmap × Range and Bitmap × Ranges collapse to None(len).
    let zero_half: Vec<bool> = (0..130).map(|i| i < 65 && i % 2 == 0).collect();
    let bmp_half = RowSelection::from_bit_buf(dirty_offset_bit_buf(&zero_half, 7, true));
    assert!(matches!(
        bmp_half
            .intersect(&RowSelection::from_range(130, 65..130))
            .repr(),
        SelectionRepr::None(130)
    ));
    assert!(matches!(
        bmp_half
            .intersect(&RowSelection::from_ranges(130, [65..90, 100..125]))
            .repr(),
        SelectionRepr::None(130)
    ));
}

#[test]
fn representation_equivalence_matrix_across_all_variants() {
    // Build a catalog of representative models covering all 5 variants and edge lengths.
    let mut models: Vec<Vec<bool>> = Vec::new();
    for len in [0usize, 1, 63, 64, 65] {
        models.push(vec![false; len]); // None
        models.push(vec![true; len]); // All
        if len >= 2 {
            // Single partial Range
            let mut m = vec![false; len];
            m[len / 4..(len * 3 / 4).max(len / 4 + 1)].fill(true);
            models.push(m);
            // Multi-range Ranges / alternating
            models.push((0..len).map(|i| i % 2 == 0).collect());
            // Scattered across word boundaries
            models.push((0..len).map(|i| i == 0 || i == len - 1).collect());
        }
    }
    let mut rng = Rng(0x5a1e_c701);
    for _ in 0..40 {
        models.push(rng.mask(140));
    }

    let make_variants = |model: &[bool]| -> Vec<RowSelection> {
        let mut out = vec![canonical_ranges_selection(model)];
        for &off in &[0usize, 1, 7, 63] {
            let outer = off % 2 == 1;
            out.push(RowSelection::from_bit_buf(dirty_offset_bit_buf(
                model, off, outer,
            )));
        }
        out
    };

    // Unary queries, PartialEq across representations, any_selected_in, and slice_selected.
    for model in &models {
        let variants = make_variants(model);
        let expected_bounds = ref_selected_bounds(model);
        for (i, sel) in variants.iter().enumerate() {
            check(sel, model);
            assert_eq!(SelectionCursor::selected_bounds(sel), expected_bounds);
            for other in &variants[i..] {
                assert_eq!(sel, other);
                assert_eq!(other, sel);
            }
            for &(s, e) in &[
                (0, 0),
                (0, model.len()),
                (0, 1),
                (1, 64),
                (63, 65),
                (64, 65),
                (model.len().saturating_sub(1), model.len() + 5),
                (model.len(), model.len() + 3),
                (5, 2),
            ] {
                assert_eq!(
                    sel.any_selected_in(s..e),
                    ref_any_selected_in(model, s..e),
                    "any_selected_in({s}..{e}) len={}",
                    model.len()
                );
            }
            let total_sel = model.iter().filter(|&&b| b).count();
            for &(skip, take) in &[
                (0, 0),
                (0, total_sel),
                (0, total_sel + 5),
                (0, 1),
                (1, 1),
                (1, 3),
                (total_sel / 2, 1),
                (total_sel / 2, 64),
                (total_sel.saturating_sub(1), 10),
                (total_sel, 5),
            ] {
                let mut seen = 0usize;
                let expected: Vec<bool> = model
                    .iter()
                    .map(|&b| {
                        if !b {
                            return false;
                        }
                        let ord = seen;
                        seen += 1;
                        ord >= skip && ord < skip.saturating_add(take)
                    })
                    .collect();
                check(&sel.slice_selected(skip, take), &expected);
            }
        }
    }

    // Binary operations (intersects, intersect, union, and_then, slice) across all 5x5 variant pairs.
    let pair_models: Vec<Vec<bool>> = vec![
        vec![],
        vec![false; 65],
        vec![true; 65],
        {
            let mut v = vec![false; 65];
            v[10..50].fill(true);
            v
        },
        (0..65)
            .map(|i| (5..15).contains(&i) || (40..60).contains(&i))
            .collect(),
        (0..65).map(|i| i % 2 == 0).collect(),
        (0..130)
            .map(|i| i % 5 == 0 || (60..70).contains(&i))
            .collect(),
        vec![true; 1],
        vec![false; 1],
        vec![true; 64],
    ];

    for ma in &pair_models {
        let va = vec![
            canonical_ranges_selection(ma),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(ma, 7, true)),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(ma, 63, false)),
        ];
        for mb in &pair_models {
            let vb = vec![
                canonical_ranges_selection(mb),
                RowSelection::from_bit_buf(dirty_offset_bit_buf(mb, 1, true)),
                RowSelection::from_bit_buf(dirty_offset_bit_buf(mb, 63, true)),
            ];
            let out_len = ma.len().max(mb.len());
            let pa = padded(ma, out_len);
            let pb = padded(mb, out_len);
            let exp_and: Vec<bool> = pa.iter().zip(&pb).map(|(&x, &y)| x && y).collect();
            let exp_or: Vec<bool> = pa.iter().zip(&pb).map(|(&x, &y)| x || y).collect();
            let exp_intersects = exp_and.iter().any(|&b| b);

            for sa in &va {
                for sb in &vb {
                    assert_eq!(sa.intersects(sb), exp_intersects);
                    assert_eq!(sb.intersects(sa), exp_intersects);
                    let inter = sa.intersect(sb);
                    check(&inter, &exp_and);
                    assert_eq!(inter, sb.intersect(sa));
                    let uni = sa.union(sb);
                    check(&uni, &exp_or);
                    assert_eq!(uni, sb.union(sa));

                    let mut rel_it = mb.iter();
                    let exp_then: Vec<bool> = ma
                        .iter()
                        .map(|&x| x && rel_it.next().copied().unwrap_or(false))
                        .collect();
                    check(&sa.and_then(sb), &exp_then);
                }
            }
        }
    }
}

#[test]
fn selection_cursor_equivalence_and_stop_at_skip_across_all_variants() {
    // 1. Targeted word-boundary gap cases (62, 63, 64, 65, cross-word, straddling cap,
    //    and bit-63 -> bit-0 boundary gap of exact length 63).
    let mut edge_models: Vec<Vec<bool>> = Vec::new();
    for gap_len in [1usize, 9, 10, 62, 63, 64, 65, 100] {
        for lead in [0usize, 1, 7, 63, 64] {
            let mut m = vec![false; lead];
            m.extend(std::iter::repeat_n(true, 1 + (lead % 5)));
            m.extend(std::iter::repeat_n(false, gap_len));
            m.extend(std::iter::repeat_n(true, 5));
            m.extend(std::iter::repeat_n(false, 70));
            edge_models.push(m);
        }
    }
    // Exact bit-63 = 1 followed by 63 zeros (bits 0..63 of next word) then bit 63 = 1.
    let mut exact_63_at_word_start = vec![false; 140];
    exact_63_at_word_start[0] = true;
    exact_63_at_word_start[63] = true;
    exact_63_at_word_start[127] = true;
    edge_models.push(exact_63_at_word_start);

    // Alternating 1010... bitmap over 256 rows: with min_gap_len = 64, stop_at_skip must NEVER fire.
    let alt256: Vec<bool> = (0..256).map(|i| i % 2 == 0).collect();
    let alt_bmp = RowSelection::from_bit_buf(dirty_offset_bit_buf(&alt256, 7, true));
    let mut alt_cur = SelectionCursor::new(alt_bmp);
    let mut callback_hits = 0usize;
    let w = alt_cur.take_window_stopping_at(256, 64, |_| {
        callback_hits += 1;
        true
    });
    assert_eq!(callback_hits, 0);
    check_window(&w, &alt256);

    // Verify all edge models across canonical ranges + unverified bitmaps at offsets 0, 1, 7, 63.
    let mut rng = Rng(0x7e57_c0de);
    for _ in 0..80 {
        edge_models.push(rng.mask(260));
    }

    for model in &edge_models {
        let variants = [
            canonical_ranges_selection(model),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(model, 0, true)),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(model, 1, false)),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(model, 7, true)),
            RowSelection::from_bit_buf(dirty_offset_bit_buf(model, 63, true)),
        ];
        // Synthetic page boundaries spaced every 17, 63, or 80 rows.
        let page_stride = match rng.below(3) {
            0 => 17usize,
            1 => 63,
            _ => 80,
        };
        let has_page_within = |gap: &Range<usize>| {
            let aligned_start = gap.start.div_ceil(page_stride) * page_stride;
            aligned_start + page_stride <= gap.end
        };

        for &min_gap_len in &[1usize, 10, 63, 64, 100] {
            for sel in &variants {
                let mut cur = SelectionCursor::new(sel.clone());
                let mut pos = 0usize;
                let mut rebuilt = Vec::with_capacity(model.len());
                let mut step = 0usize;

                while !cur.is_finished() {
                    assert_eq!(cur.remaining_rows(), model.len() - pos);
                    assert_eq!(
                        cur.remaining_selected(),
                        model[pos..].iter().filter(|&&b| b).count()
                    );
                    assert_eq!(cur.next_row_selected(), model[pos]);
                    assert_eq!(
                        cur.is_remaining_contiguous(),
                        ref_is_remaining_contiguous(model, pos),
                        "is_remaining_contiguous pos={pos} len={}",
                        model.len()
                    );

                    // Occasionally consume leading skip before peeking/taking.
                    if step.is_multiple_of(3) {
                        let expected_skip = ref_take_leading_skip(model, pos);
                        let actual_skip = cur.take_leading_skip();
                        assert_eq!(actual_skip, expected_skip);
                        rebuilt.extend(std::iter::repeat_n(false, actual_skip));
                        pos += actual_skip;
                        if cur.is_finished() {
                            break;
                        }
                    }

                    let max_len = match step % 6 {
                        0 => 1,
                        1 => 13,
                        2 => 63,
                        3 => 64,
                        4 => 65,
                        _ => 150,
                    };

                    // Peek must match reference and never mutate cursor state.
                    let before_rem_rows = cur.remaining_rows();
                    let before_rem_sel = cur.remaining_selected();
                    let peeked =
                        cur.peek_next_selected_range(max_len, min_gap_len, |g| has_page_within(&g));
                    let expected_peek =
                        ref_peek_next_selected_range(model, pos, max_len, min_gap_len, |g| {
                            has_page_within(&g)
                        });
                    assert_eq!(
                        peeked, expected_peek,
                        "peek pos={pos} max_len={max_len} min_gap={min_gap_len}"
                    );
                    assert_eq!(cur.remaining_rows(), before_rem_rows);
                    assert_eq!(cur.remaining_selected(), before_rem_sel);

                    let expected_cap =
                        ref_stop_cap(model, pos, max_len, min_gap_len, |g| has_page_within(&g));
                    let win =
                        cur.take_window_stopping_at(max_len, min_gap_len, |g| has_page_within(&g));
                    assert_eq!(
                        win.len(),
                        expected_cap,
                        "stop cap pos={pos} max_len={max_len} min_gap={min_gap_len}"
                    );
                    check_window(&win, &model[pos..pos + expected_cap]);
                    rebuilt.extend(win.to_boolean_buffer().iter());
                    pos += expected_cap;
                    step += 1;
                }
                assert_eq!(rebuilt, *model);
                assert_eq!(cur.remaining_rows(), 0);
                assert_eq!(cur.remaining_selected(), 0);
                assert!(cur.is_remaining_contiguous());
                assert!(!cur.next_row_selected());
            }
        }
    }
}

#[test]
fn selection_cursor_release_storage_and_finish_preserve_counters() {
    let model: Vec<bool> = (0..130).map(|i| i % 2 == 0).collect();
    let ranges_sel = canonical_ranges_selection(&model);
    let bitmap_sel = RowSelection::from_bit_buf(dirty_offset_bit_buf(&model, 7, true));

    for sel in [ranges_sel, bitmap_sel] {
        let mut cur = SelectionCursor::new(sel.clone());
        assert!(cur.retains_storage());
        let w = cur.take_window(20);
        assert_eq!(w.len(), 20);
        let rem_rows = cur.remaining_rows();
        let rem_sel = cur.remaining_selected();
        assert_eq!(rem_rows, 110);
        assert_eq!(rem_sel, 55);

        cur.release_storage();
        assert!(!cur.retains_storage());
        assert!(!cur.is_finished());
        assert_eq!(cur.remaining_rows(), rem_rows);
        assert_eq!(cur.remaining_selected(), rem_sel);

        let mut cur2 = SelectionCursor::new(sel);
        assert!(cur2.retains_storage());
        cur2.finish();
        assert!(!cur2.retains_storage());
        assert!(cur2.is_finished());
        assert_eq!(cur2.remaining_rows(), 0);
        assert_eq!(cur2.remaining_selected(), 0);
    }
}

#[test]
fn from_excluded_bit_buf_inverts_every_window_shape_and_collapses_uniform() {
    // 1. Lengths spanning 0, partial word (<64), exact word multiples (64, 128),
    //    and multi-word + remainder (65, 127, 129, 195), with uniform prefixes,
    //    suffix flips, and mixed patterns across non-zero bit offsets and dirty
    //    outer bits.
    for len in [0usize, 1, 2, 7, 63, 64, 65, 127, 128, 129, 195] {
        let mut patterns: Vec<Vec<bool>> = vec![vec![false; len], vec![true; len]];
        if len > 0 {
            let mut only_first = vec![false; len];
            only_first[0] = true;
            patterns.push(only_first);

            let mut only_last = vec![false; len];
            only_last[len - 1] = true;
            patterns.push(only_last);

            let mut all_but_first = vec![true; len];
            all_but_first[0] = false;
            patterns.push(all_but_first);

            let mut all_but_last = vec![true; len];
            all_but_last[len - 1] = false;
            patterns.push(all_but_last);

            patterns.push((0..len).map(|i| i % 2 == 0).collect());
            patterns.push((0..len).map(|i| i == len / 2).collect());
            patterns.push((0..len).map(|i| i != len / 2).collect());
        }

        for excluded in &patterns {
            let expected: Vec<bool> = excluded.iter().map(|&b| !b).collect();
            let all_excluded = excluded.iter().all(|&b| b);
            let none_excluded = excluded.iter().all(|&b| !b);

            for offset in [0usize, 1, 7, 63, 65] {
                for outer in [false, true] {
                    let unverified = dirty_offset_bit_buf(excluded, offset, outer);
                    assert!(unverified.known_set_count().is_none() || len == 0);
                    let verified = unverified.clone().verify();

                    for buf in [unverified, verified] {
                        let sel = RowSelection::from_excluded_bit_buf(&buf);
                        check(&sel, &expected);
                        if len == 0 || all_excluded {
                            assert!(matches!(sel.repr(), SelectionRepr::None(n) if *n == len));
                        } else if none_excluded {
                            assert!(matches!(sel.repr(), SelectionRepr::All(n) if *n == len));
                        } else {
                            assert!(
                                matches!(sel.repr(), SelectionRepr::Bitmap(b) if b.known_set_count().is_some())
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn from_excluded_ranges_handles_unsorted_overlapping_adjacent_inverted_and_oob() {
    assert_eq!(
        RowSelection::from_excluded_ranges(0, std::iter::once(0..5)),
        RowSelection::none(0)
    );
    assert!(matches!(
        RowSelection::from_excluded_ranges(10, []).repr(),
        SelectionRepr::All(10)
    ));
    let inverted = Range { start: 8, end: 3 };
    assert!(matches!(
        RowSelection::from_excluded_ranges(10, [inverted.clone(), 4..4, 10..20]).repr(),
        SelectionRepr::All(10)
    ));
    assert!(matches!(
        RowSelection::from_excluded_ranges(10, [0..4, 2..6, 6..15]).repr(),
        SelectionRepr::None(10)
    ));

    // Boundary single-row exclusions collapse to Range.
    let drop_first = RowSelection::from_excluded_ranges(10, std::iter::once(0..1));
    assert!(matches!(
        drop_first.repr(),
        SelectionRepr::Range { len: 10, rows } if *rows == (1..10)
    ));
    let drop_last = RowSelection::from_excluded_ranges(10, std::iter::once(9..100));
    assert!(matches!(
        drop_last.repr(),
        SelectionRepr::Range { len: 10, rows } if *rows == (0..9)
    ));

    // Unsorted, overlapping, contained, adjacent, and equal-start ranges.
    let sel = RowSelection::from_excluded_ranges(
        20,
        [14..16, inverted, 5..8, 5..10, 6..7, 10..12, 15..17, 25..30],
    );
    let expected: Vec<bool> = (0..20)
        .map(|i| !(5..12).contains(&i) && !(14..17).contains(&i))
        .collect();
    check(&sel, &expected);
    assert!(matches!(sel.repr(), SelectionRepr::Ranges { .. }));
}
