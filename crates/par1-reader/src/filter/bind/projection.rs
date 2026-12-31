//! Projection helpers for mapping original schema paths onto selected filter
//! columns.

use par1_ir::schema::{ParquetField, ParquetFieldKind};

/// Returns whether any physical primitive leaf beneath `node` is marked `true`
/// in `selected`.
pub(crate) fn any_selected(node: &ParquetField, selected: &[bool]) -> bool {
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        match cur.kind() {
            ParquetFieldKind::Primitive { leaf } => {
                if selected.get(*leaf).copied().unwrap_or(false) {
                    return true;
                }
            }
            ParquetFieldKind::Struct { children } => stack.extend(children.iter()),
            ParquetFieldKind::List { element } => stack.push(element),
            ParquetFieldKind::Map { key, value } => {
                stack.push(key);
                stack.push(value);
            }
        }
    }
    false
}

/// Translates an original struct child index path (`orig_path`) under `root`
/// into projected child indices containing only subtrees selected by `selected`.
pub(crate) fn project_struct_path(
    root: &ParquetField,
    orig_path: &[usize],
    selected: &[bool],
) -> Vec<usize> {
    let mut projected = Vec::with_capacity(orig_path.len());
    let mut cur = root;
    for &orig_idx in orig_path {
        let ParquetFieldKind::Struct { children } = cur.kind() else {
            unreachable!("FieldPath::children only traverses Struct nodes");
        };
        let proj_idx = children[..orig_idx]
            .iter()
            .filter(|child| any_selected(child, selected))
            .count();
        projected.push(proj_idx);
        cur = &children[orig_idx];
    }
    projected
}
