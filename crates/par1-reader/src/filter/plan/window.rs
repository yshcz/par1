//! Window-level expression plan ([`WindowExprPlan`]) and cost-ordered
//! compilation from [`BoundExprNode`].

use super::cost::{is_expensive_pred, physical_leaf_cost_rank};
use super::expr::{WindowExprLeaf, WindowExprNode};
use crate::filter::optimize::expr::{BoundExprLeaf, BoundExprNode};

/// Compiled per-row-group execution plan for a compound `CompiledFilter::Expr`.
#[derive(Debug, Clone)]
pub(crate) struct WindowExprPlan {
    root: WindowExprNode,
    /// Sorted unique physical `BoundColumn` indices referenced by `root`.
    col_indices: Vec<usize>,
}

impl WindowExprPlan {
    /// Compiles `root` into a cost-ordered [`WindowExprPlan`] using
    /// `base_col_indices` (mapping `batch_root` -> `BoundColumn` index) and
    /// `leaf_tier` (returning cold tier `3` dict / `4` fixed / `5` bytes for a
    /// physical Parquet leaf index).
    pub(crate) fn compile(
        root: &BoundExprNode,
        base_col_indices: &[usize],
        leaf_tier: &mut impl FnMut(usize) -> u8,
    ) -> Self {
        // Pass 1: count references per physical `col_idx` so leaves know
        // whether they are the sole consumer of their column in this expr.
        let max_col = base_col_indices.iter().copied().max().map_or(0, |m| m + 1);
        let mut col_ref_counts = vec![0u32; max_col];
        let mut col_indices = Vec::new();
        {
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                match node {
                    BoundExprNode::Literal(_) => {}
                    BoundExprNode::Not(inner) => stack.push(inner),
                    BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                        stack.extend(children.iter());
                    }
                    BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                        BoundExprLeaf::Physical { batch_root, .. }
                        | BoundExprLeaf::Group { batch_root, .. } => {
                            let col_idx = base_col_indices[*batch_root];
                            if col_ref_counts[col_idx] == 0 {
                                col_indices.push(col_idx);
                            }
                            col_ref_counts[col_idx] = col_ref_counts[col_idx].saturating_add(1);
                        }
                        BoundExprLeaf::Virtual { .. } => {}
                    },
                }
            }
        }
        par1_ir::sort::sort_usize(&mut col_indices);

        // Pass 2: build `WindowExprNode` iteratively and sort `And`/`Or` children
        // cheapest-first `(cost_rank, leaf_count)` to maximize short-circuiting.
        enum Frame<'a> {
            Enter(&'a BoundExprNode),
            BuildNot,
            BuildAnd(usize),
            BuildOr(usize),
        }

        let mut work = vec![Frame::Enter(root)];
        // Each item: `(node, cost_rank, leaf_count)`.
        let mut out: Vec<(WindowExprNode, u8, u32)> = Vec::new();
        let mut next_leaf_id = 0usize;

        while let Some(frame) = work.pop() {
            match frame {
                Frame::Enter(node) => match node {
                    BoundExprNode::Literal(v) => out.push((WindowExprNode::Literal(*v), 0, 0)),
                    BoundExprNode::Not(inner) => {
                        work.push(Frame::BuildNot);
                        work.push(Frame::Enter(inner));
                    }
                    BoundExprNode::And(children) => {
                        work.push(Frame::BuildAnd(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    BoundExprNode::Or(children) => {
                        work.push(Frame::BuildOr(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                        BoundExprLeaf::Physical {
                            pred,
                            is_two_valued,
                            batch_root,
                            batch_struct_path,
                            ..
                        } => {
                            let col_idx = base_col_indices[*batch_root];
                            let tier = leaf_tier(pred.target.leaf);
                            let is_expensive = is_expensive_pred(&pred.kind);
                            let rank = physical_leaf_cost_rank(
                                &pred.kind,
                                tier,
                                !batch_struct_path.is_empty(),
                                is_expensive,
                            );
                            let leaf_id = next_leaf_id;
                            next_leaf_id += 1;
                            out.push((
                                WindowExprNode::Leaf(Box::new(WindowExprLeaf::Physical {
                                    leaf_id,
                                    col_idx,
                                    struct_path: batch_struct_path.clone(),
                                    kind: pred.kind.clone(),
                                    is_two_valued: *is_two_valued,
                                    is_expensive,
                                    unique_col_ref: col_ref_counts[col_idx] == 1,
                                })),
                                rank,
                                1,
                            ));
                        }
                        BoundExprLeaf::Group {
                            condition,
                            batch_root,
                            batch_struct_path,
                            ..
                        } => {
                            let col_idx = base_col_indices[*batch_root];
                            out.push((
                                WindowExprNode::Leaf(Box::new(WindowExprLeaf::Group {
                                    col_idx,
                                    struct_path: batch_struct_path.clone(),
                                    condition: condition.clone(),
                                })),
                                5,
                                1,
                            ));
                        }
                        BoundExprLeaf::Virtual { pred, .. } => {
                            out.push((
                                WindowExprNode::Leaf(Box::new(WindowExprLeaf::Virtual {
                                    pred: pred.clone(),
                                })),
                                1,
                                1,
                            ));
                        }
                    },
                },
                Frame::BuildNot => {
                    let (inner, rank, leaves) = out.pop().expect("BuildNot expects child");
                    out.push((WindowExprNode::Not(Box::new(inner)), rank, leaves));
                }
                Frame::BuildAnd(n) | Frame::BuildOr(n) => {
                    let is_and = matches!(frame, Frame::BuildAnd(_));
                    let start = out.len() - n;
                    let mut items: Vec<(WindowExprNode, u8, u32)> = out.drain(start..).collect();
                    items.sort_by_key(|&(_, rank, leaves)| (rank, leaves));
                    if items.len() == 1 {
                        out.push(items.pop().expect("single fused child"));
                        continue;
                    }
                    let min_rank = items.first().map_or(0, |&(_, r, _)| r);
                    let total_leaves: u32 = items
                        .iter()
                        .fold(0u32, |acc, &(_, _, l)| acc.saturating_add(l));
                    let children: Vec<WindowExprNode> =
                        items.into_iter().map(|(e, _, _)| e).collect();
                    let node = if is_and {
                        WindowExprNode::And(children)
                    } else {
                        WindowExprNode::Or(children)
                    };
                    out.push((node, min_rank.saturating_add(1), total_leaves));
                }
            }
        }

        let (root, _, _) = out.pop().expect("compile produces root WindowExprNode");
        Self { root, col_indices }
    }

    #[inline]
    pub(crate) fn root(&self) -> &WindowExprNode {
        &self.root
    }

    #[inline]
    pub(crate) fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }
}
