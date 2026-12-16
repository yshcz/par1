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

    fn selectors(&mut self, max: usize) -> Vec<RowSelector> {
        (0..self.below(max))
            .map(|_| RowSelector {
                count: self.below(20),
                skip: self.below(2) == 0,
            })
            .collect()
    }
}

fn bools(s: &RowSelection) -> Vec<bool> {
    let bitmap = s.to_mask();
    let mask = bitmap.mask();
    (0..mask.len()).map(|i| mask.is_valid(i)).collect()
}

fn from_bools(mask: &[bool]) -> RowSelection {
    let mut builder = BitBufferBuilder::new(mask.len());
    builder.append_slice(mask);
    RowSelection::from_mask(builder.finish_bitmap().mask())
}

#[test]
fn native_masks_keep_bit_window_and_selection_ranks() {
    let mut builder = BitBufferBuilder::new(140);
    builder.append_n(67, true);
    builder.append_slice(&(0..65).map(|i| i % 32 == 0).collect::<Vec<_>>());
    builder.append_n(8, true);
    let bitmap = builder.finish_bitmap().slice(67, 65).unwrap();
    let selection = RowSelection::from_mask(bitmap.mask());
    assert_eq!(selection.selected_rows(), 3);
    assert_eq!(selection.to_mask().mask().known_valid_count(), Some(3));
    assert_eq!(
        RowSelection::from_mask(selection.to_mask().mask()),
        selection
    );

    let mut window = WindowSelection::All(65);
    window.and_mask(bitmap.mask());
    let mut relative = BitBufferBuilder::new(8);
    relative.append_slice(&[true, true, false, true, true]);
    let relative = relative.finish_bitmap().slice(1, 3).unwrap();
    window.and_relative(relative.mask());
    assert!(window.selected_indices().eq([0, 64]));
    let packed = window.to_mask();
    assert_eq!(packed.len(), 65);
    assert_eq!(packed.count_set(), 2);
    assert_eq!(RowSelection::from_mask(packed.mask()).selected_rows(), 2);
}

/// The invariants of the representation, and its counts against `model`.
fn check(s: &RowSelection, model: &[bool]) {
    assert_eq!(bools(s), model);
    assert_eq!(s.total_rows(), model.len());
    let selected = model.iter().filter(|&&b| b).count();
    assert_eq!(s.selected_rows(), selected);
    assert_eq!(s.selects_none(), selected == 0);
    assert_eq!(s.selects_all(), selected == model.len());
    let runs: Vec<RowSelector> = s.selectors().collect();
    assert_eq!(runs, s.selectors);
    assert_eq!(RowSelection::from_selectors(runs), *s);
    assert!(s.selectors.iter().all(|r| r.count > 0));
    assert!(s.selectors.windows(2).all(|w| w[0].skip != w[1].skip));
    assert_eq!(s.selectors.iter().map(|r| r.count).sum::<usize>(), s.total);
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
    let s = RowSelection::from_selectors(vec![
        RowSelector {
            count: 2,
            skip: true,
        },
        RowSelector {
            count: 0,
            skip: false,
        },
        RowSelector {
            count: 1,
            skip: true,
        },
        RowSelector {
            count: 3,
            skip: false,
        },
    ]);
    check(&s, &[false, false, false, true, true, true]);
    assert_eq!(s.selectors.len(), 2);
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
fn rows_past_usize_max_are_dropped() {
    let s = RowSelection::from_selectors(vec![
        RowSelector {
            count: usize::MAX - 1,
            skip: true,
        },
        RowSelector {
            count: 5,
            skip: false,
        },
    ]);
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
        check(&RowSelection::from_ranges(total, ranges), &model);

        let selectors = rng.selectors(12);
        let model: Vec<bool> = selectors
            .iter()
            .flat_map(|r| std::iter::repeat_n(!r.skip, r.count))
            .collect();
        let s = RowSelection::from_selectors(selectors);
        check(&s, &model);
        assert_eq!(s, from_bools(&model), "one representation per selection");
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
    // All kept merges to a single run.
    let all = RowSelection::from_page_mask(12, &pages, &[true, true, true, true]);
    check(&all, &[true; 12]);
    assert_eq!(all.selectors().len(), 1);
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
fn coords(cur: &OwnedSelectionCursor, sel: &RowSelection) -> (usize, usize) {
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
    let mut cur = OwnedSelectionCursor::new(empty.clone());
    assert!(cur.is_finished());
    assert_eq!(coords(&cur, &empty), (0, 0));
    assert_eq!(cur.remaining_rows(), 0);
    assert_eq!(cur.take_window(64), WindowSelection::None(0));

    // Uniform all-selected and all-skipped use zero-alloc All/None variants.
    let all = RowSelection::all(130);
    let mut cur = OwnedSelectionCursor::new(all.clone());
    assert_eq!(cur.take_window(64), WindowSelection::All(64));
    assert_eq!(coords(&cur, &all), (64, 64));
    assert_eq!(cur.take_window(65), WindowSelection::All(65));
    assert_eq!(coords(&cur, &all), (129, 129));
    assert_eq!(cur.take_window(64), WindowSelection::All(1));
    assert!(cur.is_finished());
    assert_eq!(cur.take_window(10), WindowSelection::None(0));

    let none = RowSelection::none(70);
    let mut cur = OwnedSelectionCursor::new(none.clone());
    assert_eq!(cur.take_window(63), WindowSelection::None(63));
    assert_eq!(coords(&cur, &none), (63, 0));
    assert_eq!(cur.take_window(64), WindowSelection::None(7));
    assert!(cur.is_finished());

    // Randomized model check across edge window sizes.
    let mut rng = Rng(303);
    for _ in 0..400 {
        let model = rng.mask(260);
        let sel = from_bools(&model);
        let mut cur = OwnedSelectionCursor::new(sel.clone());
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
        w_and.and_mask(Mask::try_new(mask.values(), mask.offset(), mask.len()).unwrap());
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
        w_rel.and_relative(Mask::try_new(mask.values(), mask.offset(), mask.len()).unwrap());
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
                let mut bm_builder = BitBufferBuilder::new(len);
                bm_builder.append_slice(&mask_bools);
                let bm = bm_builder.finish_bitmap();

                let mut base_builder = BitBufferBuilder::new(len);
                base_builder.append_slice(&base);
                let base_bm = base_builder.finish_bitmap();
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
            let mut b = BitBufferBuilder::new(len);
            b.append_slice(&bits);
            let bm = b.finish_bitmap();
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
