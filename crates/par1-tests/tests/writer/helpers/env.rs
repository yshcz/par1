//! Environment settings for the writer integration tests.

#![allow(dead_code, reason = "each test binary uses a subset")]

/// `name` parsed as a number, or `default` if it is not set.
pub fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map_or(default, |s| s.parse().expect(name))
}

/// Enables longer sweeps when `PAR1_FULL_TESTS` is set, for example
/// `PAR1_FULL_TESTS=1 cargo test -p par1-tests --test writer`.
pub fn full() -> bool {
    std::env::var_os("PAR1_FULL_TESTS").is_some()
}

/// The first seed of a test of random cases: `PAR1_SEED`, else `default`.
pub fn seed(default: u64) -> u64 {
    env("PAR1_SEED", default)
}

/// The number of random cases of a test: `PAR1_CASES`, else `default`.
pub fn num_cases(default: u64) -> u64 {
    env("PAR1_CASES", default)
}

/// Whether tests print what they check besides failures: `PAR1_VERBOSE`.
pub fn verbose() -> bool {
    std::env::var_os("PAR1_VERBOSE").is_some()
}
