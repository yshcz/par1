//! Arrow data types, input representations, and byte statistics integration tests.

mod bool_flba;
mod byte_buffers;
mod byte_statistics;
mod composed_input;
mod dictionary_cache;
mod dictionary_input;
mod geospatial;
mod ree_nullable_values;
mod representation;
mod roundtrip;
#[expect(
    clippy::module_inception,
    reason = "preserves the original types/types.rs layout in the unified binary"
)]
mod types;
mod widths;
