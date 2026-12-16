use super::tests::{bits, fixed, ints, list, visit_legacy};
use super::*;
use crate::input::LegacyColumn;
use par1_ir::column::IrData as C;
use par1_ir::{IrColumn, IrNulls};

fn structure(child: IrColumn, offset: usize, len: usize, mask: Option<IrNulls>) -> IrColumn {
    IrColumn::new(C::Struct(vec![child]), offset, len, mask).unwrap()
}

fn assert_same_as_gather(column: &IrColumn, field: &IrField) {
    use crate::leaf::collect;
    let input = LegacyColumn {
        col: column,
        ty: field.data_type(),
    };
    let mut bulk = Vec::new();
    let mut gathered = Vec::new();
    visit_root(input, field, column.len(), false, &mut (), &mut bulk).unwrap();
    collect(
        input,
        field,
        column.len(),
        false,
        false,
        &mut Vec::new(),
        &mut (),
        &mut gathered,
    )
    .unwrap();
    assert_eq!(bulk.len(), gathered.len());
    for (bulk, gathered) in bulk.iter().zip(&gathered) {
        let a = bulk.levels().unwrap();
        let b = gathered.levels().unwrap();
        assert_eq!(
            (a.max_def, a.max_rep, &a.def, a.rep()),
            (b.max_def, b.max_rep, &b.def, b.rep())
        );
        let written = |leaf: &WriteLeaf, row| {
            let levels = leaf.levels().unwrap();
            let data = leaf.data();
            if let Some(keyed) = data.as_keyed() {
                let vals = keyed.values.as_scalar_slice::<i32>("Int32").unwrap();
                (levels.slot(row)..levels.slot(row + 1))
                    .filter(|&i| keyed.nulls.is_none_or(|m| m.is_valid(i)))
                    .map(|i| vals[keyed.keys[i] as usize])
                    .collect::<Vec<_>>()
            } else {
                let flat = data.as_flat().unwrap();
                let vals = flat.as_scalar_slice::<i32>("Int32").unwrap();
                (levels.slot(row)..levels.slot(row + 1))
                    .filter(|&i| flat.validity().is_none_or(|m| m.is_valid(i)))
                    .map(|i| vals[i])
                    .collect::<Vec<_>>()
            }
        };
        for row in 0..column.len() {
            assert_eq!(written(bulk, row), written(gathered, row), "row {row}");
        }
    }
}

#[test]
fn randomized_sliced_and_nullable_composition_matches_gather() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let leaf = IrField::new("element", D::Int32, true);
    let list_ty = |field| D::List(Box::new(field));
    let fixed_ty = |field| D::FixedSizeList(Box::new(field), 2);
    let structure_ty = |field| D::Struct(vec![field]);
    let f = |ty| IrField::new("element", ty, true);
    let mut rng = StdRng::seed_from_u64(0xda3f);
    for _ in 0..96 {
        let mut mask = |len: usize| {
            let mut bytes = vec![0; (len + 3).div_ceil(8)];
            rng.fill(&mut bytes[..]);
            Some(IrNulls::new(IrBuf::from_vec(bytes), 3, len, None).unwrap())
        };
        let payload = ints((0..28).collect(), 1, 27, mask(27));
        for kind in 0..5 {
            let payload = payload.clone();
            let (column, ty) = match kind {
                0 => (
                    structure(fixed(payload, 1, 6, mask(6)), 1, 4, mask(4)),
                    structure_ty(f(fixed_ty(leaf.clone()))),
                ),
                1 => (
                    list(
                        fixed(payload, 1, 6, mask(6)),
                        vec![0, 1, 1, 3, 4, 6],
                        1,
                        4,
                        mask(4),
                    ),
                    list_ty(f(fixed_ty(leaf.clone()))),
                ),
                2 => (
                    fixed(
                        list(
                            payload,
                            vec![0, 1, 1, 4, 5, 5, 6, 9, 10, 13, 17, 21],
                            1,
                            10,
                            mask(10),
                        ),
                        1,
                        4,
                        mask(4),
                    ),
                    fixed_ty(f(list_ty(leaf.clone()))),
                ),
                3 => (
                    structure(
                        list(
                            structure(payload, 1, 10, mask(10)),
                            vec![0, 1, 1, 2, 3, 6, 10],
                            1,
                            5,
                            mask(5),
                        ),
                        1,
                        4,
                        mask(4),
                    ),
                    structure_ty(f(list_ty(f(structure_ty(leaf.clone()))))),
                ),
                _ => (
                    list(
                        list(
                            payload,
                            vec![0, 1, 1, 4, 5, 5, 6, 9, 10, 13, 17, 21],
                            1,
                            10,
                            mask(10),
                        ),
                        vec![0, 1, 3, 3, 5, 9],
                        1,
                        4,
                        mask(4),
                    ),
                    list_ty(f(list_ty(leaf.clone()))),
                ),
            };
            assert_same_as_gather(&column, &f(ty));
        }
    }
}

#[test]
fn required_repeated_values_and_map_keys_are_checked_only_when_reached() {
    let item = IrField::new("element", D::Int32, false);
    let field = |ty| IrField::new("root", ty, true);
    for fixed_size in [false, true] {
        let field = field(if fixed_size {
            D::FixedSizeList(Box::new(item.clone()), 2)
        } else {
            D::List(Box::new(item.clone()))
        });
        for expose in [false, true] {
            let child = ints(vec![1, 2, 3, 4], 0, 4, Some(bits(0b1110, 0, 4)));
            let mask = Some(bits(if expose { 0b11 } else { 0b10 }, 0, 2));
            let column = if fixed_size {
                fixed(child, 0, 2, mask)
            } else {
                list(child, vec![0, 2, 4], 0, 2, mask)
            };
            assert_eq!(
                visit_legacy(&column, &field, 2, &mut Vec::new()).is_err(),
                expose
            );
        }
    }
    let entries = IrField::new(
        "entries",
        D::Struct(vec![
            IrField::new("key", D::Int32, false),
            IrField::new("value", D::Int32, true),
        ]),
        false,
    );
    let field = field(D::Map(Box::new(entries), false));
    for entries_null in [false, true] {
        for expose in [false, true] {
            let nulls = || Some(bits(0b10, 0, 2));
            let keys = ints(vec![1, 2], 0, 2, if entries_null { None } else { nulls() });
            let values = ints(vec![3, 4], 0, 2, None);
            let entries = IrColumn::new(
                C::Struct(vec![keys, values]),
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
                visit_legacy(&column, &field, 2, &mut Vec::new()).is_err(),
                expose
            );
        }
    }
}
