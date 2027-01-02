use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use par1_format::metadata::{ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use par1_format::types::{PhysicalType, Repetition};
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::IrBuf;
use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_schema};
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::{IrColumn, IrData};

use super::{FilterRuntime, run_filters, run_virtual_prepass};
use crate::adaptive::{AdaptiveFeedback, ColdStartKey, FilterFeedback, rank_adaptive_filters};
use crate::decode::binding::{BoundColumn, FilterBinding};
use crate::decode::output::OutputPlan;
use crate::decode::row_group::{RowGroupDecoder, RowGroupDecoderConfig};
use crate::decode::state::DecodeState;
use crate::decode::window::{FilterProgress, RowWindow, WindowColumn};
use crate::file::ParquetFooter;
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::ScanFilterPlan;
use crate::filter::predicate::CompileContext;
use crate::filter::{
    DynamicPredicateSource, FilterOrder, ScalarValue, ScanFilter, ValuePredicate, col,
    row_group_index, row_number,
};
use crate::selection::{RowSelection, WindowSelection};
use crate::settings::VirtualColumn;
use crate::value::ChunkOptions;

fn feedback(rows_in: u64, rows_out: u64, run_nanos: u64) -> FilterFeedback {
    let mut fb = FilterFeedback::default();
    fb.add_window(rows_in, rows_out, rows_in, run_nanos);
    fb
}

struct MutableDyn {
    generation: AtomicU64,
    pred: Mutex<Option<ValuePredicate>>,
}

impl MutableDyn {
    fn new(pred: Option<ValuePredicate>) -> Arc<Self> {
        Arc::new(Self {
            generation: AtomicU64::new(0),
            pred: Mutex::new(pred),
        })
    }

    fn set(&self, pred: Option<ValuePredicate>) {
        let mut slot = self.pred.lock().unwrap();
        *slot = pred;
        self.generation.fetch_add(1, AtomicOrdering::Release);
    }
}

impl DynamicPredicateSource for MutableDyn {
    fn snapshot(&self) -> crate::filter::PredicateSnapshot {
        let pred = self.pred.lock().unwrap();
        crate::filter::PredicateSnapshot::new(
            self.generation.load(AtomicOrdering::Acquire),
            pred.clone(),
        )
    }

    fn generation(&self) -> u64 {
        self.generation.load(AtomicOrdering::Acquire)
    }
}

fn test_virtual_fixture(row_counts: &[i64]) -> (ParquetFooter, crate::settings::ResolvedColumns) {
    let c0 = PrimitiveType::builder("id", PhysicalType::INT64)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap()
        .into();
    let root = GroupType::builder("root")
        .with_fields(vec![c0])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let mapping = parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();
    let rgs: Vec<RowGroupMetadata> = row_counts
        .iter()
        .map(|&n| RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n))
        .collect();
    let total_rows: i64 = row_counts.iter().copied().sum();
    let footer = ParquetFooter::from_decoded(
        Arc::new(DecodedFooter::new(
            FileProperties::new(2, total_rows, None, None, None),
            schema,
            rgs.into(),
        )),
        100,
    );
    let resolved = crate::settings::ResolvedColumns {
        leaves: mapping.leaves(),
        mapping,
    };
    (footer, resolved)
}

fn test_decode_state(row_group: usize, rg_rows: usize, with_selected_col: bool) -> DecodeState {
    let (schema, columns) = if with_selected_col {
        let schema = Arc::new(IrSchema::new(vec![IrField::new(
            "id",
            IrType::Int64,
            false,
        )]));
        let col_descr = Arc::new(par1_format::schema::ColumnDescriptor::new(
            Arc::new(
                PrimitiveType::builder("id", PhysicalType::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .build()
                    .unwrap(),
            ),
            0,
            0,
            par1_format::schema::ColumnPath::new(vec!["id".to_string()]),
        ));
        let cols: Arc<[BoundColumn]> =
            Arc::from(vec![BoundColumn::flat(0, col_descr, IrType::Int64)]);
        (schema, cols)
    } else {
        (Arc::new(IrSchema::new(vec![])), Arc::from(Vec::new()))
    };
    let phys_count = columns.len();
    RowGroupDecoder::new(RowGroupDecoderConfig {
        row_group,
        selection: RowSelection::all(rg_rows),
        output_plan: OutputPlan::new(schema, phys_count, None),
        columns,
        batch_size: 1024,
        batch_bytes: usize::MAX,
        window_rows: 1024,
        options: ChunkOptions::default(),
        filters: None,
        leaf_page_indexes: Vec::new(),
        payload_page_indexes: Vec::new(),
        interval_boundaries: Vec::new(),
        dictionary_pruning: true,
        dict_filter_budget: 0,
    })
    .state
}

fn build_virtual_runtime(
    footer: &ParquetFooter,
    resolved: &crate::settings::ResolvedColumns,
    vcols: &[VirtualColumn],
    filters: &[ScanFilter],
    order: FilterOrder,
    row_group: usize,
    file_row_offset: i64,
) -> FilterRuntime {
    let view = footer.view();
    let ctl = CompileContext {
        parquet_schema: view.schema(),
        mapping: &resolved.mapping,
        virtual_columns: vcols,
        utf8_replace: false,
        semantics: crate::settings::PredicateSemantics::new(),
    };
    let plan = Arc::new(ScanFilterPlan::compile(&ctl, filters, order).unwrap());
    let skip_filter = vec![false; plan.filters().len()];
    let bindings: Arc<[FilterBinding]> =
        Arc::from(vec![FilterBinding::Virtual; plan.filters().len()]);
    let mut chunks = RowGroupChunkCache::new();
    let adaptive = AdaptiveFeedback::default();
    FilterRuntime::new(
        plan,
        skip_filter,
        bindings,
        view,
        row_group,
        file_row_offset,
        &mut chunks,
        &adaptive,
    )
    .unwrap()
}

fn make_window(rg_start: usize, sel: WindowSelection, columns: Vec<WindowColumn>) -> RowWindow {
    RowWindow {
        rg_start,
        sel,
        pre_filter_sel: None,
        columns,
        filter_progress: FilterProgress::START,
        peeked: false,
        filter_accounted: false,
        shared_view_columns: Vec::new(),
        expr_leaf_masks: Vec::new(),
    }
}

fn sparse_window_selection(len: usize, keep: &[usize]) -> WindowSelection {
    let mut bb = BitBuilder::new(len);
    for i in 0..len {
        bb.append(keep.contains(&i));
    }
    WindowSelection::from_mask(bb.finish_bit_buf().mask())
}

#[test]
fn rank_adaptive_filters_keeps_tier0_virtual_ahead_of_physical() {
    // id 0: physical fixed-width filter (tier 4)
    // id 1: structured virtual filter (tier 0: VirtualPred / VirtualDynamic)
    // id 2: opaque virtual callback (tier 1: VirtualColumn / pure-virtual Batch)
    let keys = [
        ColdStartKey {
            tier: 4,
            compressed_bytes: 512,
            id: 0,
        },
        ColdStartKey {
            tier: 0,
            compressed_bytes: 0,
            id: 1,
        },
        ColdStartKey {
            tier: 1,
            compressed_bytes: 0,
            id: 2,
        },
    ];

    // Tier 0 with 0 drops (Bucket 2) still ranks ahead of a dropping
    // physical filter (Bucket 0), while opaque Tier 1 demotes behind it.
    let stats_bucket2 = [
        feedback(1000, 100, 2000),
        feedback(1000, 1000, 100),
        feedback(1000, 1000, 100),
    ];
    assert_eq!(rank_adaptive_filters(&keys, &stats_bucket2), vec![1, 0, 2]);

    // After VirtualDynamic tightening resets its feedback to unobserved
    // (Bucket 1), it still ranks ahead of a dropping physical filter.
    let stats_bucket1 = [
        feedback(1000, 100, 2000),
        FilterFeedback::default(),
        feedback(1000, 1000, 100),
    ];
    assert_eq!(rank_adaptive_filters(&keys, &stats_bucket1), vec![1, 0, 2]);
}

#[test]
fn rank_adaptive_filters_orders_multiple_tier0_by_bucket() {
    let keys = [
        ColdStartKey {
            tier: 0,
            compressed_bytes: 0,
            id: 0,
        },
        ColdStartKey {
            tier: 0,
            compressed_bytes: 0,
            id: 1,
        },
        ColdStartKey {
            tier: 0,
            compressed_bytes: 0,
            id: 2,
        },
        ColdStartKey {
            tier: 4,
            compressed_bytes: 128,
            id: 3,
        },
    ];
    // id 0: Tier 0 non-dropping (Bucket 2)
    // id 1: Tier 0 unobserved (Bucket 1)
    // id 2: Tier 0 dropping (Bucket 0)
    // id 3: Tier 4 dropping (Bucket 0) -> still behind all Tier 0 filters
    let stats = [
        feedback(1000, 1000, 100),
        FilterFeedback::default(),
        feedback(1000, 200, 100),
        feedback(1000, 50, 100),
    ];
    assert_eq!(rank_adaptive_filters(&keys, &stats), vec![2, 1, 0, 3]);
}

#[test]
fn filter_runtime_evaluates_static_virtual_pred_directly_on_windows() {
    let (footer, resolved) = test_virtual_fixture(&[20, 20]);
    let vcols = [
        VirtualColumn::row_number_with_offset("rn_pos", 1_000),
        VirtualColumn::row_number_with_offset("rn_neg", -50),
        VirtualColumn::row_group_index("rg"),
    ];

    // Window covers RG 1 (`file_row_offset = 20`), `rg_start = 4`, len = 10 ->
    // 0-based file rows 24..34 (`rn_pos`: 1024..1034, `rn_neg`: -26..-16).
    let run_case = |filters: &[ScanFilter],
                    sel: WindowSelection,
                    use_prepass: bool,
                    order: FilterOrder|
     -> Vec<usize> {
        let mut state = test_decode_state(1, 20, false);
        let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, filters, order, 1, 20);
        assert!(rt.has_active_zero_io_virtual_filters());
        let mut win = make_window(4, sel, Vec::new());
        if use_prepass {
            run_virtual_prepass(&mut state, Some(&mut rt), &mut win).unwrap();
        } else {
            run_filters(&mut state, Some(&mut rt), &mut win, None).unwrap();
        }
        assert!(win.filters_done());
        win.sel.selected_indices().collect()
    };

    let sparse = sparse_window_selection(10, &[1, 3, 5, 7, 9]);
    let cases: &[(&str, Vec<ScanFilter>, WindowSelection, Vec<usize>)] = &[
        (
            "always_true",
            vec![row_number().is_not_null().into()],
            WindowSelection::All(10),
            (0..10).collect(),
        ),
        (
            "always_false",
            vec![row_number().is_null().into()],
            WindowSelection::All(10),
            vec![],
        ),
        (
            "rg_eq_match",
            vec![col("rg").eq(1_i64).into()],
            sparse.clone(),
            vec![1, 3, 5, 7, 9],
        ),
        (
            "rg_eq_miss",
            vec![row_group_index().eq(0_i64).into()],
            WindowSelection::All(10),
            vec![],
        ),
        (
            "rn_eq_hit",
            vec![row_number().eq(27_i64).into()],
            WindowSelection::All(10),
            vec![3],
        ),
        (
            "rn_eq_miss_out_of_window",
            vec![row_number().eq(50_i64).into()],
            WindowSelection::All(10),
            vec![],
        ),
        (
            "rn_eq_miss_unselected_sparse",
            vec![row_number().eq(26_i64).into()],
            sparse.clone(),
            vec![],
        ),
        (
            "rn_ne_partial",
            vec![row_number().ne(27_i64).into()],
            sparse.clone(),
            vec![1, 5, 7, 9],
        ),
        (
            "rn_ne_single_selected_drop",
            vec![row_number().ne(27_i64).into()],
            sparse_window_selection(10, &[3]),
            vec![],
        ),
        (
            "rn_ne_miss_out_of_window",
            vec![row_number().ne(50_i64).into()],
            sparse.clone(),
            vec![1, 3, 5, 7, 9],
        ),
        (
            "rn_ne_miss_unselected_sparse",
            vec![row_number().ne(26_i64).into()],
            sparse.clone(),
            vec![1, 3, 5, 7, 9],
        ),
        (
            "rn_range_partial",
            vec![row_number().between(26_i64, 30_i64).into()],
            WindowSelection::All(10),
            vec![2, 3, 4, 5, 6],
        ),
        (
            "rn_range_covers_all_sparse",
            vec![row_number().between(25_i64, 33_i64).into()],
            sparse.clone(),
            vec![1, 3, 5, 7, 9],
        ),
        (
            "rn_range_skips_sparse_gap",
            vec![row_number().between(25_i64, 28_i64).into()],
            sparse_window_selection(10, &[0, 5]),
            vec![],
        ),
        (
            "rn_in_covers_all_bounds",
            vec![row_number().is_in([25_i64, 26, 27]).into()],
            sparse_window_selection(10, &[1, 3]),
            vec![1, 3],
        ),
        (
            "rn_pos_in_and_rn_neg_not_in",
            vec![
                col("rn_pos").is_in([1_025_i64, 1_027, 1_029, 1_033]).into(),
                col("rn_neg").not_in([-23_i64, -17]).into(),
            ],
            sparse.clone(),
            vec![1, 5],
        ),
        (
            "rn_not_in_drops_all_bounds",
            vec![row_number().not_in([25_i64, 26, 27]).into()],
            sparse_window_selection(10, &[1, 3]),
            vec![],
        ),
    ];

    for (label, filters, sel, want) in cases {
        for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
            for use_prepass in [false, true] {
                assert_eq!(
                    run_case(filters, sel.clone(), use_prepass, order),
                    *want,
                    "mismatch for {label} (order={order:?}, prepass={use_prepass})"
                );
            }
        }
    }

    // Verify `WindowColumn::Selected` compaction and drop when a static
    // `VirtualPred` narrows or empties a window directly in `FilterRuntime`.
    let mut state = test_decode_state(1, 20, true);
    let mut rt = build_virtual_runtime(
        &footer,
        &resolved,
        &vcols,
        &[row_number().between(26_i64, 29_i64).into()],
        FilterOrder::Fixed,
        1,
        20,
    );
    let vals = IrColumn::try_new(
        IrData::from_scalar(IrBuf::from_vec((24_i64..34).collect::<Vec<_>>())),
        0,
        10,
        None,
    )
    .unwrap();
    let mut win = make_window(
        4,
        WindowSelection::All(10),
        vec![WindowColumn::Selected {
            col: vals,
            rel_pos: None,
        }],
    );
    run_filters(&mut state, Some(&mut rt), &mut win, None).unwrap();
    assert_eq!(
        win.sel.selected_indices().collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );
    match &mut win.columns[0] {
        WindowColumn::Selected { col, rel_pos } => {
            let gathered =
                WindowColumn::materialize_selected(col.clone(), &IrType::Int64, rel_pos.clone())
                    .unwrap();
            assert_eq!(
                gathered.as_scalar_slice::<i64>().unwrap(),
                &[26_i64, 27, 28, 29]
            );
        }
        other => panic!("expected compacted Selected column, got {other:?}"),
    }

    // Dropping every remaining row turns `WindowColumn::Selected` into `Consumed`.
    let mut rt_empty = build_virtual_runtime(
        &footer,
        &resolved,
        &vcols,
        &[row_number().eq(999_i64).into()],
        FilterOrder::Fixed,
        1,
        20,
    );
    let vals2 = IrColumn::try_new(
        IrData::from_scalar(IrBuf::from_vec((0_i64..10).collect::<Vec<_>>())),
        0,
        10,
        None,
    )
    .unwrap();
    let mut win_empty = make_window(
        4,
        WindowSelection::All(10),
        vec![WindowColumn::Selected {
            col: vals2,
            rel_pos: None,
        }],
    );
    run_filters(&mut state, Some(&mut rt_empty), &mut win_empty, None).unwrap();
    assert!(win_empty.sel.is_empty());
    assert!(matches!(win_empty.columns[0], WindowColumn::Consumed));
}

#[test]
fn filter_runtime_evaluates_virtual_dynamic_and_tightening_directly() {
    let (footer, resolved) = test_virtual_fixture(&[30, 30]);
    let vcols = [VirtualColumn::row_number_with_offset("rn_pos", 100)];

    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        let dyn_rn = MutableDyn::new(None);
        let dyn_rg = MutableDyn::new(Some(ValuePredicate::Eq(ScalarValue::Int64(1))));
        let filters = vec![
            ScanFilter::from(col("rn_pos").ge(132_i64)),
            ScanFilter::dynamic(
                row_number(),
                Arc::clone(&dyn_rn) as Arc<dyn DynamicPredicateSource>,
            ),
            ScanFilter::dynamic(
                row_group_index(),
                Arc::clone(&dyn_rg) as Arc<dyn DynamicPredicateSource>,
            ),
        ];
        let mut state = test_decode_state(1, 30, false);
        let mut rt = build_virtual_runtime(&footer, &resolved, &vcols, &filters, order, 1, 30);

        // Window 0 (rg_start = 0, file rows 30..40, rn_pos 130..140):
        // static `rn_pos >= 132` keeps 2..10; `dyn_rn` is None; `dyn_rg == 1` matches.
        let mut w0 = make_window(0, WindowSelection::All(10), Vec::new());
        run_filters(&mut state, Some(&mut rt), &mut w0, None).unwrap();
        assert_eq!(
            w0.sel.selected_indices().collect::<Vec<_>>(),
            (2..10).collect::<Vec<_>>()
        );
        assert_eq!(rt.dynamic_generations[1], Some(0));

        // Tighten `dyn_rn` to `row_number() <= 45` before Window 1 (file rows 40..50).
        dyn_rn.set(Some(ValuePredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Int64(45), true)),
        }));
        let mut w1 = make_window(10, WindowSelection::All(10), Vec::new());
        run_virtual_prepass(&mut state, Some(&mut rt), &mut w1).unwrap();
        assert!(w1.filters_done());
        assert_eq!(
            w1.sel.selected_indices().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );
        assert_eq!(rt.dynamic_generations[1], Some(1));

        // Tighten `dyn_rg` to `row_group_index() != 1` before Window 2 (file rows 50..60):
        // eliminates entire window cleanly.
        dyn_rg.set(Some(ValuePredicate::NotEq(ScalarValue::Int64(1))));
        let mut w2 = make_window(20, WindowSelection::All(10), Vec::new());
        run_filters(&mut state, Some(&mut rt), &mut w2, None).unwrap();
        assert!(w2.sel.is_empty());
        assert_eq!(rt.dynamic_generations[2], Some(1));

        // Window evaluator directly returns `Err` when `offset + file_row_offset + rg_start + max_rel`
        // overflows `i64`.
        let overflow_filters = vec![ScanFilter::from(col("rn_pos").ge(0_i64))];
        let mut overflow_state = test_decode_state(1, 30, false);
        let mut overflow_rt = build_virtual_runtime(
            &footer,
            &resolved,
            &vcols,
            &overflow_filters,
            order,
            1,
            i64::MAX - 50,
        );
        let mut w_ovf = make_window(0, WindowSelection::All(10), Vec::new());
        let err = run_filters(
            &mut overflow_state,
            Some(&mut overflow_rt),
            &mut w_ovf,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            err.kind(),
            par1_format::errors::ParquetErrorKind::General(_)
        ));
    }
}
