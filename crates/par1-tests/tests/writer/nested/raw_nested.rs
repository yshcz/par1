//! Nested arrays from an independent raw-`ArrayData` generator
//! (`raw/generate.rs`), random writer properties including per-column
//! properties addressed by nested leaf paths, compared with the reference.
//! `PAR1_SEED` / `PAR1_CASES` select the seeds.

use crate::helpers;
use crate::helpers::invariants;
use crate::helpers::raw;

use invariants::reference::run_seeds;

fn run(seed: u64) -> Vec<String> {
    let (schema, _batch, batches, p) = raw::check::case(seed);
    raw::check::check_case(seed, schema, batches, p)
}

#[test]
fn random_nested_vs_reference() {
    let start = helpers::seed(0);
    let count = helpers::num_cases(50);
    run_seeds(start, count, run);
}

#[test]
fn generator_builds_valid_arrays() {
    use arrow::array::Array;
    use rand::RngExt;
    use raw::generate::{Gen, Params, random_field};

    let p = Params::default();

    for seed in 0..300 {
        let mut g = Gen::new(seed, &p);
        let f = random_field(&mut g.rng, "c", 3, &p);
        let len = g.rng.random_range(0..50);
        let a = g.array(&f, &vec![true; len], &vec![false; len]);
        a.to_data().validate_full().unwrap();
        assert_eq!(a.len(), len);
    }
}
