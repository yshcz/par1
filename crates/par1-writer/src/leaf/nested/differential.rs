use std::ops::Range;

use par1_ir::buffer::RawBuf;
use par1_ir::offset::ListViewRanges;
use par1_ir::schema::IrMap;
use par1_ir::{IrColumn, Validity};

use super::tests::{bits, fixed, ints, list, visit_ir};
use super::*;
use crate::input::IrColumnInput;
use crate::leaf::{FlatLeafValues, LeafPayload};

fn structure(child: IrColumn, offset: usize, len: usize, mask: Option<Validity>) -> IrColumn {
    IrColumn::from_struct(vec![child], offset, len, mask).unwrap()
}

fn list_view(
    child: IrColumn,
    offsets: Vec<i32>,
    sizes: Vec<i32>,
    offset: usize,
    len: usize,
    mask: Option<Validity>,
) -> IrColumn {
    let ranges = ListViewRanges::try_new(
        IrBuf::from_vec(offsets),
        IrBuf::from_vec(sizes),
        offset,
        len,
        child.len(),
    )
    .unwrap();
    IrColumn::from_list_view(ranges, child, mask).unwrap()
}

fn large_list_view(
    child: IrColumn,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    offset: usize,
    len: usize,
    mask: Option<Validity>,
) -> IrColumn {
    let ranges = ListViewRanges::try_new(
        IrBuf::from_vec(offsets),
        IrBuf::from_vec(sizes),
        offset,
        len,
        child.len(),
    )
    .unwrap();
    IrColumn::from_large_list_view(ranges, child, mask).unwrap()
}

struct ExpectedLeaf {
    max_def: u8,
    max_rep: u8,
    def: Vec<u8>,
    rep: Option<Vec<u8>>,
    rows: Vec<Vec<i32>>,
}

#[derive(Clone, Copy)]
struct StepNode<'a> {
    input: IrColumnInput<'a>,
    repeated: bool,
    nullable: bool,
}

fn node_range(node: StepNode<'_>, row: usize) -> Range<usize> {
    let input = node.input;
    let off = input.offset();
    match input.kind().unwrap() {
        InputKind::List32 { offsets, child } => {
            read_list_range::<i32>(input.bytes(offsets), off, row, child.len()).unwrap()
        }
        InputKind::List64 { offsets, child } => {
            read_list_range::<i64>(input.bytes(offsets), off, row, child.len()).unwrap()
        }
        InputKind::ListView32 {
            offsets,
            sizes,
            child,
        } => read_list_view_range::<i32>(
            input.bytes(offsets),
            input.bytes(sizes),
            off,
            row,
            child.len(),
        )
        .unwrap(),
        InputKind::ListView64 {
            offsets,
            sizes,
            child,
        } => read_list_view_range::<i64>(
            input.bytes(offsets),
            input.bytes(sizes),
            off,
            row,
            child.len(),
        )
        .unwrap(),
        InputKind::FixedList { size, child } => {
            read_fixed_range(off, row, size as usize, child.len()).unwrap()
        }
        _ => panic!("expected repeated node"),
    }
}

fn gather_i32_leaves<'a>(
    input: IrColumnInput<'a>,
    field: &IrField,
    rows: usize,
    path: &mut Vec<StepNode<'a>>,
    out: &mut Vec<ExpectedLeaf>,
) {
    let nullable = field.is_nullable();
    match (field.data_type(), input.kind().unwrap()) {
        (D::Struct(fields), InputKind::Struct { .. }) => {
            path.push(StepNode {
                input,
                repeated: false,
                nullable,
            });
            for (i, child) in fields.iter().enumerate() {
                gather_i32_leaves(input.child(i), child, rows, path, out);
            }
            path.pop();
        }
        (D::List(elem), InputKind::List32 { child, .. })
        | (D::LargeList(elem), InputKind::List64 { child, .. })
        | (D::ListView(elem), InputKind::ListView32 { child, .. })
        | (D::LargeListView(elem), InputKind::ListView64 { child, .. })
        | (D::FixedSizeList(elem, _), InputKind::FixedList { child, .. }) => {
            path.push(StepNode {
                input,
                repeated: true,
                nullable,
            });
            gather_i32_leaves(child, elem, rows, path, out);
            path.pop();
        }
        (D::Int32, InputKind::Fixed { data, .. }) => {
            let vals = typed_slice::<i32>(input.bytes(data), input.offset(), input.len()).unwrap();
            let max_rep = path.iter().filter(|n| n.repeated).count() as u8;
            let max_def =
                max_rep + path.iter().filter(|n| n.nullable).count() as u8 + u8::from(nullable);
            let mut def = Vec::new();
            let mut rep = Vec::new();
            let mut row_vals = Vec::with_capacity(rows);

            #[expect(clippy::too_many_arguments, reason = "recursive test gatherer")]
            fn walk(
                path: &[StepNode<'_>],
                leaf_val: Option<BitSlice<'_>>,
                leaf_nullable: bool,
                vals: &[i32],
                row: usize,
                d: u8,
                r: u8,
                depth: u8,
                def: &mut Vec<u8>,
                rep: &mut Vec<u8>,
                cur: &mut Vec<i32>,
            ) {
                let Some((&node, rest)) = path.split_first() else {
                    if leaf_val.is_some_and(|m| !m.is_valid(row)) {
                        assert!(leaf_nullable);
                        def.push(d);
                    } else {
                        def.push(d + u8::from(leaf_nullable));
                        cur.push(vals[row]);
                    }
                    rep.push(r);
                    return;
                };
                if node.input.validity().is_some_and(|m| !m.is_valid(row)) {
                    assert!(node.nullable);
                    def.push(d);
                    rep.push(r);
                    return;
                }
                let next_d = d + u8::from(node.nullable);
                if node.repeated {
                    let range = node_range(node, row);
                    if range.is_empty() {
                        def.push(next_d);
                        rep.push(r);
                        return;
                    }
                    for (i, slot) in range.enumerate() {
                        walk(
                            rest,
                            leaf_val,
                            leaf_nullable,
                            vals,
                            slot,
                            next_d + 1,
                            if i == 0 { r } else { depth + 1 },
                            depth + 1,
                            def,
                            rep,
                            cur,
                        );
                    }
                } else {
                    walk(
                        rest,
                        leaf_val,
                        leaf_nullable,
                        vals,
                        node.input.offset() + row,
                        next_d,
                        r,
                        depth,
                        def,
                        rep,
                        cur,
                    );
                }
            }

            let leaf_val = input.validity();
            for row in 0..rows {
                let mut cur = Vec::new();
                walk(
                    path, leaf_val, nullable, vals, row, 0, 0, 0, &mut def, &mut rep, &mut cur,
                );
                row_vals.push(cur);
            }
            out.push(ExpectedLeaf {
                max_def,
                max_rep,
                def,
                rep: (max_rep != 0).then_some(rep),
                rows: row_vals,
            });
        }
        other => panic!("unsupported test fixture shape: {:?}", other.0),
    }
}

fn read_i32_row(leaf: &WriteLeaf, row: usize) -> Vec<i32> {
    let levels = leaf.levels().unwrap();
    let data = leaf.data();
    if let Some(keyed) = data.as_keyed() {
        let vals = keyed.values.as_scalar_slice::<i32>("Int32").unwrap();
        (levels.slot(row)..levels.slot(row + 1))
            .filter(|&i| keyed.nulls.is_none_or(|m| m.is_valid(i)))
            .map(|i| vals[keyed.keys[i] as usize])
            .collect()
    } else {
        let flat = data.as_flat().unwrap();
        let vals = flat.as_scalar_slice::<i32>("Int32").unwrap();
        (levels.slot(row)..levels.slot(row + 1))
            .filter(|&i| flat.validity().is_none_or(|m| m.is_valid(i)))
            .map(|i| vals[i])
            .collect()
    }
}

fn assert_same_as_gather(column: &IrColumn, field: &IrField) {
    let input = IrColumnInput::new(column, field.data_type());
    let mut actual = Vec::new();
    let mut expected = Vec::new();
    visit_ir(column, field, column.len(), &mut actual).unwrap();
    gather_i32_leaves(input, field, column.len(), &mut Vec::new(), &mut expected);
    assert_eq!(actual.len(), expected.len());
    for (bulk, want) in actual.iter().zip(&expected) {
        let levels = bulk.levels().unwrap();
        assert_eq!(
            (levels.max_def, levels.max_rep, &levels.def, levels.rep()),
            (want.max_def, want.max_rep, &want.def, want.rep.as_deref())
        );
        for (row, want_row) in want.rows.iter().enumerate() {
            assert_eq!(&read_i32_row(bulk, row), want_row, "row {row}");
        }
    }
}

#[test]
fn randomized_sliced_and_nullable_composition_matches_gather() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let leaf = IrField::new("element", D::Int32, true);
    let list_ty = |field| D::List(Box::new(field));
    let view_ty = |field| D::ListView(Box::new(field));
    let large_view_ty = |field| D::LargeListView(Box::new(field));
    let fixed_ty = |field| D::FixedSizeList(Box::new(field), 2);
    let structure_ty = |field| D::Struct(vec![field].into_boxed_slice());
    let f = |ty| IrField::new("element", ty, true);
    let mut rng = StdRng::seed_from_u64(0xda3f);

    let random_ranges = |rng: &mut StdRng, total: usize, child_len: usize| {
        let mut offsets = Vec::with_capacity(total);
        let mut sizes = Vec::with_capacity(total);
        for _ in 0..total {
            let start = rng.random_range(0..=child_len);
            let max_size = (child_len - start).min(4);
            let size = rng.random_range(0..=max_size);
            offsets.push(start as i32);
            sizes.push(size as i32);
        }
        (offsets, sizes)
    };

    let mask = |rng: &mut StdRng, len: usize| {
        let mut bytes = vec![0; (len + 3).div_ceil(8)];
        rng.fill(&mut bytes[..]);
        Validity::try_new(RawBuf::from_vec(bytes), 3, len).unwrap()
    };

    for _ in 0..96 {
        let payload_mask = mask(&mut rng, 27);
        let payload = ints((0..28).collect(), 1, 27, payload_mask);
        for kind in 0..10 {
            let payload = payload.clone();
            let (column, ty) = match kind {
                0 => {
                    let m6 = mask(&mut rng, 6);
                    let m4 = mask(&mut rng, 4);
                    (
                        structure(fixed(payload, 1, 6, m6), 1, 4, m4),
                        structure_ty(f(fixed_ty(leaf.clone()))),
                    )
                }
                1 => {
                    let m6 = mask(&mut rng, 6);
                    let m4 = mask(&mut rng, 4);
                    (
                        list(fixed(payload, 1, 6, m6), vec![0, 1, 1, 3, 4, 6], 1, 4, m4),
                        list_ty(f(fixed_ty(leaf.clone()))),
                    )
                }
                2 => {
                    let m10 = mask(&mut rng, 10);
                    let m4 = mask(&mut rng, 4);
                    (
                        fixed(
                            list(
                                payload,
                                vec![0, 1, 1, 4, 5, 5, 6, 9, 10, 13, 17, 21],
                                1,
                                10,
                                m10,
                            ),
                            1,
                            4,
                            m4,
                        ),
                        fixed_ty(f(list_ty(leaf.clone()))),
                    )
                }
                3 => {
                    let m10 = mask(&mut rng, 10);
                    let m5 = mask(&mut rng, 5);
                    let m4 = mask(&mut rng, 4);
                    (
                        structure(
                            list(
                                structure(payload, 1, 10, m10),
                                vec![0, 1, 1, 2, 3, 6, 10],
                                1,
                                5,
                                m5,
                            ),
                            1,
                            4,
                            m4,
                        ),
                        structure_ty(f(list_ty(f(structure_ty(leaf.clone()))))),
                    )
                }
                4 => {
                    let m10 = mask(&mut rng, 10);
                    let m4 = mask(&mut rng, 4);
                    (
                        list(
                            list(
                                payload,
                                vec![0, 1, 1, 4, 5, 5, 6, 9, 10, 13, 17, 21],
                                1,
                                10,
                                m10,
                            ),
                            vec![0, 1, 3, 3, 5, 9],
                            1,
                            4,
                            m4,
                        ),
                        list_ty(f(list_ty(leaf.clone()))),
                    )
                }
                5 => {
                    let (offs, sizes) = random_ranges(&mut rng, 6, payload.len());
                    let m4 = mask(&mut rng, 4);
                    (
                        list_view(payload, offs, sizes, 1, 4, m4),
                        view_ty(leaf.clone()),
                    )
                }
                6 => {
                    let m8 = mask(&mut rng, 8);
                    let inner = list(payload, vec![0, 1, 1, 4, 5, 5, 6, 9, 10, 13], 1, 8, m8);
                    let (offs, sizes) = random_ranges(&mut rng, 6, 8);
                    let offs64 = offs.into_iter().map(i64::from).collect();
                    let sizes64 = sizes.into_iter().map(i64::from).collect();
                    let m4 = mask(&mut rng, 4);
                    (
                        large_list_view(inner, offs64, sizes64, 1, 4, m4),
                        large_view_ty(f(list_ty(leaf.clone()))),
                    )
                }
                7 => {
                    let (offs, sizes) = random_ranges(&mut rng, 7, 10);
                    let m10 = mask(&mut rng, 10);
                    let m5 = mask(&mut rng, 5);
                    let m4 = mask(&mut rng, 4);
                    let inner_struct = structure(payload, 2, 10, m10);
                    let inner_view = list_view(inner_struct, offs, sizes, 1, 5, m5);
                    (
                        list(inner_view, vec![0, 1, 1, 2, 3, 5], 1, 4, m4),
                        list_ty(f(view_ty(f(structure_ty(leaf.clone()))))),
                    )
                }
                8 => {
                    let (inner_o, inner_s) = random_ranges(&mut rng, 7, payload.len());
                    let m5 = mask(&mut rng, 5);
                    let inner = list_view(payload, inner_o, inner_s, 1, 5, m5);
                    let (outer_o, outer_s) = random_ranges(&mut rng, 6, 5);
                    let m4 = mask(&mut rng, 4);
                    (
                        list_view(inner, outer_o, outer_s, 1, 4, m4),
                        view_ty(f(view_ty(leaf.clone()))),
                    )
                }
                _ => {
                    let (offs, sizes) = random_ranges(&mut rng, 6, 6);
                    let m6 = mask(&mut rng, 6);
                    let m4 = mask(&mut rng, 4);
                    (
                        list_view(fixed(payload, 1, 6, m6), offs, sizes, 1, 4, m4),
                        view_ty(f(fixed_ty(leaf.clone()))),
                    )
                }
            };
            assert_same_as_gather(&column, &f(ty));
        }
    }
}

#[test]
fn sibling_list_beside_list_view_stays_flat_and_sliced_struct_children_align() {
    let plain_buf = vec![100i32, 200, 300, 400];
    let plain_ptr = plain_buf.as_ptr().cast::<u8>();
    let plain_col = list(ints(plain_buf, 0, 4, None), vec![0, 2, 2, 4], 0, 3, None);

    let left = ints(vec![99, 10, 20, 30], 0, 4, None);
    let right = ints(vec![88, 1, 2, 3], 0, 4, None);
    let entry_struct = IrColumn::from_struct(vec![left, right], 1, 3, bits(0b101, 0, 3)).unwrap();
    let view_col = list_view(entry_struct, vec![2, 0, 1], vec![1, 2, 0], 0, 3, None);

    let entry_ty = D::Struct(
        vec![
            IrField::new("l", D::Int32, false),
            IrField::new("r", D::Int32, false),
        ]
        .into_boxed_slice(),
    );
    let root_ty = D::Struct(
        vec![
            IrField::new(
                "plain",
                D::List(Box::new(IrField::new("item", D::Int32, false))),
                false,
            ),
            IrField::new(
                "view",
                D::ListView(Box::new(IrField::new("item", entry_ty, true))),
                false,
            ),
        ]
        .into_boxed_slice(),
    );
    let root = IrColumn::from_struct(vec![plain_col, view_col], 0, 3, None).unwrap();
    let field = IrField::new("root", root_ty, false);

    let mut leaves = Vec::new();
    visit_ir(&root, &field, 3, &mut leaves).unwrap();
    assert_eq!(leaves.len(), 3);
    let LeafPayload::Flat(FlatLeafValues::Fixed { data, .. }) = leaves[0].payload() else {
        panic!("sibling list without ListView ancestor must stay flat");
    };
    assert_eq!(data.as_bytes().as_ptr(), plain_ptr);
    assert_same_as_gather(&root, &field);

    // Empty ListView (zero rows) and all-zero-length rows both succeed.
    let item = IrField::new("item", D::Int32, false);
    let view_field = IrField::new("v", D::ListView(Box::new(item)), false);
    let empty_rows = list_view(ints(vec![], 0, 0, None), vec![], vec![], 0, 0, None);
    assert_same_as_gather(&empty_rows, &view_field);
    let zero_len = list_view(
        ints(vec![7, 8], 0, 2, bits(0b00, 0, 2)),
        vec![2, 0],
        vec![0, 0],
        0,
        2,
        None,
    );
    assert_same_as_gather(&zero_len, &view_field);
}

#[test]
fn required_repeated_values_and_map_keys_are_checked_only_when_reached() {
    let item = IrField::new("element", D::Int32, false);
    let field = |ty| IrField::new("root", ty, true);
    for kind in 0..3 {
        let field = field(match kind {
            0 => D::List(Box::new(item.clone())),
            1 => D::FixedSizeList(Box::new(item.clone()), 2),
            _ => D::ListView(Box::new(item.clone())),
        });
        for expose in [false, true] {
            let child = ints(vec![1, 2, 3, 4], 0, 4, bits(0b1110, 0, 4));
            let mask = bits(if expose { 0b11 } else { 0b10 }, 0, 2);
            let column = match kind {
                0 => list(child, vec![0, 2, 4], 0, 2, mask),
                1 => fixed(child, 0, 2, mask),
                _ => list_view(child, vec![0, 2], vec![2, 2], 0, 2, mask),
            };
            assert_eq!(
                visit_ir(&column, &field, 2, &mut Vec::new()).is_err(),
                expose
            );
        }
    }
    let map = IrMap::new(
        "entries",
        IrField::new("key", D::Int32, false),
        IrField::new("value", D::Int32, true),
        false,
    );
    let field = field(D::Map(Box::new(map.clone())));
    for entries_null in [false, true] {
        for expose in [false, true] {
            let nulls = || bits(0b10, 0, 2);
            let keys = ints(vec![1, 2], 0, 2, if entries_null { None } else { nulls() });
            let values = ints(vec![3, 4], 0, 2, None);
            let entries = IrColumn::from_struct(
                vec![keys, values],
                0,
                2,
                if entries_null { nulls() } else { None },
            )
            .unwrap();
            let column = list(
                entries,
                vec![0, 1, 2],
                0,
                2,
                if expose { None } else { nulls() },
            );
            assert_eq!(
                visit_ir(&column, &field, 2, &mut Vec::new()).is_err(),
                expose
            );
        }
    }
}
