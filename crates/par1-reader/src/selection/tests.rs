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
    s.to_mask().iter().collect()
}

fn from_bools(mask: &[bool]) -> RowSelection {
    RowSelection::from_mask(BooleanBuffer::from(mask))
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
