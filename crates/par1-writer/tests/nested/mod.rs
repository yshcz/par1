//! Nested schema integration tests (Struct, List, ListView, Map, Dremel levels).

mod list_views;
#[expect(
    clippy::module_inception,
    reason = "preserves the original nested/nested.rs layout in the unified binary"
)]
mod nested;
mod nested_leaf_masks;
mod raw_nested;
mod unusual_schemas;
