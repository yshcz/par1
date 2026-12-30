//! Decoupled upstream DataFusion `.slt` differential test runner.
//!
//! Dynamically parses and executes upstream Apache DataFusion SQL logic test
//! (`.slt`) files from `PAR1_DATAFUSION_DIR` (falling back to a sibling
//! `refs/datafusion` checkout relative to `CARGO_MANIFEST_DIR` if present)
//! without vendoring any `.slt` files into this repository. Every test is
//! marked `#[ignore]` so standard offline `cargo nextest run` remains fast
//! and self-contained.
//!
//! Each supported statement and query runs against both:
//! - **Reference**: DataFusion's built-in `ParquetFormat`.
//! - **Candidate**: `par1-datafusion`'s `Par1Format` registered via
//!   [`par1_datafusion::register_par1`].
//!
//! Environment variables:
//! - `PAR1_DATAFUSION_DIR`: root of a DataFusion checkout containing
//!   `datafusion/sqllogictest/test_files/*.slt`.
//! - `PAR1_DATAFUSION_REF`: optional git ref inside `PAR1_DATAFUSION_DIR` from
//!   which `.slt` files are read (defaults to `"56.0.0"` to match the pinned
//!   `datafusion = "56.0.0"` crate when the tag exists; set to `"worktree"` to
//!   read the checked-out files directly).
//! - `PAR1_PARQUET_TESTING_DIR`: optional path to `parquet-testing/data`
//!   (defaults to `<PAR1_DATAFUSION_DIR>/parquet-testing/data`).
//! - `PAR1_SLT_FILES`: comma-separated extra `.slt` filenames (relative to
//!   `datafusion/sqllogictest/test_files/`) executed by `slt_extra_files`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use arrow::util::display::{ArrayFormatter, FormatOptions};
use arrow_array::{Array, Float16Array, Float32Array, Float64Array};
use arrow_schema::DataType;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::prelude::{SessionConfig, SessionContext};
use sqllogictest::{
    ColumnType, Condition, Control, QueryExpect, Record, SortMode, StatementExpect, parse_with_name,
};
use tempfile::TempDir;

const DEFAULT_DATAFUSION_REF: &str = "56.0.0";

/// Registers `par1-datafusion`'s `Par1FormatFactory` on the candidate
/// DataFusion [`SessionState`].
fn register_candidate_format(state: &mut SessionState) {
    par1_datafusion::register_par1(state).expect("register par1 format");
}

/// Explicit, intentionally narrow skip-list for features not supported by
/// `par1-datafusion` (Parquet modular encryption, virtual `file_row_index`
/// columns, content-defined chunking, and unsupported writer fallback
/// encodings such as `alp`).
const UNSUPPORTED_FEATURE_PATTERNS: &[(&str, &str)] = &[
    ("parquet_encryption", "Parquet modular encryption"),
    ("file_encryption", "Parquet modular encryption"),
    ("file_decryption", "Parquet modular encryption"),
    ("crypto.factory_id", "Parquet modular encryption"),
    ("encryption", "Parquet modular encryption"),
    ("file_row_index", "virtual file_row_index column"),
    ("content_defined_chunking", "content-defined chunking (CDC)"),
    ("min_chunk_size", "content-defined chunking (CDC)"),
    ("max_chunk_size", "content-defined chunking (CDC)"),
    (
        "'format.encoding' 'alp'",
        "unsupported Parquet writer fallback encoding (alp)",
    ),
    (
        "scratch/copy/alp/",
        "unsupported Parquet writer fallback encoding (alp)",
    ),
];

/// Permissive column type marker accepting all DataFusion SLT column letters
/// (`B`, `D`, `I`, `P`, `R`, `T`, `?`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AnyColumnType(char);

impl ColumnType for AnyColumnType {
    fn from_char(value: char) -> Option<Self> {
        Some(Self(value))
    }

    fn to_char(&self) -> char {
        self.0
    }
}

#[derive(Default, Debug)]
struct RunStats {
    statements_run: usize,
    queries_run: usize,
    skipped_explain: usize,
    skipped_unsupported: usize,
    skipped_missing_fixture: usize,
    skipped_condition: usize,
}

fn resolve_datafusion_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("PAR1_DATAFUSION_DIR")
        && !explicit.trim().is_empty()
    {
        let dir = PathBuf::from(explicit);
        assert!(
            dir.is_dir(),
            "PAR1_DATAFUSION_DIR does not exist or is not a directory: {}",
            dir.display()
        );
        return dir;
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in ["../../refs/datafusion", "../../../refs/datafusion"] {
        let candidate = manifest_dir.join(rel);
        if candidate.is_dir() {
            return candidate;
        }
    }

    panic!(
        "DataFusion checkout not found relative to {}; set PAR1_DATAFUSION_DIR",
        manifest_dir.display()
    );
}

fn resolve_parquet_testing_dir(df_dir: &Path) -> PathBuf {
    std::env::var("PAR1_PARQUET_TESTING_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map_or_else(
            || df_dir.join("parquet-testing").join("data"),
            PathBuf::from,
        )
}

fn build_session(pushdown: bool, is_candidate: bool) -> SessionContext {
    let mut config = SessionConfig::new().with_target_partitions(2);
    {
        let pq = &mut config.options_mut().execution.parquet;
        pq.pushdown_filters = pushdown;
        pq.reorder_filters = pushdown;
    }
    let mut state = SessionStateBuilder::new()
        .with_config(config)
        .with_default_features()
        .build();
    if is_candidate {
        register_candidate_format(&mut state);
    }
    SessionContext::new_with_state(state)
}

fn strip_leading_sql_comments(sql: &str) -> &str {
    let mut rest = sql;
    loop {
        let trimmed = rest.trim_start();
        if let Some(after_dash) = trimmed.strip_prefix("--") {
            match after_dash.find('\n') {
                Some(nl) => rest = &after_dash[nl + 1..],
                None => return "",
            }
        } else if let Some(after_block) = trimmed.strip_prefix("/*") {
            match after_block.find("*/") {
                Some(end) => rest = &after_block[end + 2..],
                None => return "",
            }
        } else {
            return trimmed;
        }
    }
}

fn is_explain_query(sql: &str) -> bool {
    let head = strip_leading_sql_comments(sql);
    let first_word = head
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_uppercase();
    first_word == "EXPLAIN"
}

fn extract_dropped_table_name(sql: &str) -> Option<String> {
    let head = strip_leading_sql_comments(sql);
    let tokens: Vec<&str> = head.split_whitespace().collect();
    if tokens.len() < 3 || !tokens[0].eq_ignore_ascii_case("DROP") {
        return None;
    }
    let mut idx = 1;
    if tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("EXTERNAL"))
    {
        idx += 1;
    }
    if !tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("TABLE") || t.eq_ignore_ascii_case("VIEW"))
    {
        return None;
    }
    idx += 1;
    if tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("IF"))
    {
        idx += 2; // IF EXISTS
    }
    let raw = *tokens.get(idx)?;
    let name = raw
        .trim_matches(|c| c == '"' || c == '`' || c == ';')
        .to_ascii_lowercase();
    (!name.is_empty()).then_some(name)
}

fn unsupported_feature_reason(sql: &str) -> Option<&'static str> {
    let lower = sql.to_ascii_lowercase();
    for &(needle, reason) in UNSUPPORTED_FEATURE_PATTERNS {
        if lower.contains(needle) {
            return Some(reason);
        }
    }
    None
}

fn conditions_allow(conditions: &[Condition]) -> bool {
    for cond in conditions {
        match cond {
            Condition::OnlyIf { label } => {
                if !label.eq_ignore_ascii_case("datafusion") {
                    return false;
                }
            }
            Condition::SkipIf { label } => {
                if label.eq_ignore_ascii_case("datafusion") {
                    return false;
                }
            }
        }
    }
    true
}

/// Rewrites relative upstream SLT file paths into per-side `TempDir` scratch
/// paths and absolute `PAR1_DATAFUSION_DIR` read-only data paths.
///
/// Returns `(rewritten_sql, missing_external_fixture)`.
fn rewrite_sql_paths(
    sql: &str,
    scratch_root: &Path,
    df_dir: &Path,
    parquet_testing_dir: &Path,
) -> (String, bool) {
    let scratch_prefix = format!("{}/", scratch_root.display());
    let slt_data_prefix = format!(
        "{}/",
        df_dir
            .join("datafusion")
            .join("sqllogictest")
            .join("test_files")
            .join("data")
            .display()
    );
    let core_data_prefix = format!(
        "{}/",
        df_dir
            .join("datafusion")
            .join("core")
            .join("tests")
            .join("data")
            .display()
    );
    let pq_testing_prefix = format!("{}/", parquet_testing_dir.display());
    let arrow_testing_dir = df_dir.join("testing").join("data");
    let arrow_testing_prefix = format!("{}/", arrow_testing_dir.display());

    let mut rewritten = sql
        .replace("test_files/scratch/", &scratch_prefix)
        .replace("test_files/data/", &slt_data_prefix)
        .replace("../core/tests/data/", &core_data_prefix)
        .replace("../../parquet-testing/data/", &pq_testing_prefix)
        .replace("../../testing/data/", &arrow_testing_prefix);

    // Handle bare `test_files/scratch` without trailing slash if present.
    rewritten = rewritten.replace(
        "test_files/scratch'",
        &format!("{}'", scratch_root.display()),
    );

    let mut missing_fixture = false;
    for literal in extract_single_quoted_literals(&rewritten) {
        let is_read_only_fixture = literal.starts_with(&pq_testing_prefix)
            || literal.starts_with(&arrow_testing_prefix)
            || literal.starts_with(&slt_data_prefix)
            || literal.starts_with(&core_data_prefix);
        if is_read_only_fixture && !Path::new(literal).exists() {
            missing_fixture = true;
            break;
        }
    }

    (rewritten, missing_fixture)
}

fn extract_single_quoted_literals(sql: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = sql.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            let start = i + 1;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    out.push(&sql[start..i]);
                    i += 1;
                    break;
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_created_table_name(sql: &str) -> Option<String> {
    let head = strip_leading_sql_comments(sql);
    let tokens: Vec<&str> = head.split_whitespace().collect();
    if tokens.len() < 4 {
        return None;
    }
    if !tokens[0].eq_ignore_ascii_case("CREATE") {
        return None;
    }
    let mut idx = 1;
    if tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("OR"))
        && tokens
            .get(idx + 1)
            .is_some_and(|t| t.eq_ignore_ascii_case("REPLACE"))
    {
        idx += 2;
    }
    if tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("EXTERNAL") || t.eq_ignore_ascii_case("UNBOUNDED"))
    {
        idx += 1;
    }
    if !tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("TABLE") || t.eq_ignore_ascii_case("VIEW"))
    {
        return None;
    }
    idx += 1;
    if tokens
        .get(idx)
        .is_some_and(|t| t.eq_ignore_ascii_case("IF"))
    {
        idx += 3; // IF NOT EXISTS
    }
    let raw = *tokens.get(idx)?;
    let name = raw
        .split('(')
        .next()
        .unwrap_or(raw)
        .trim_matches(|c| c == '"' || c == '`' || c == ';')
        .to_ascii_lowercase();
    (!name.is_empty()).then_some(name)
}

fn sql_references_skipped_table(sql: &str, skipped: &HashSet<String>) -> bool {
    if skipped.is_empty() {
        return false;
    }
    let lower = sql.to_ascii_lowercase();
    for tbl in skipped {
        // Match identifier boundaries so `t` does not accidentally match `table`.
        for (pos, _) in lower.match_indices(tbl.as_str()) {
            let before_ok = pos == 0
                || !lower.as_bytes()[pos - 1].is_ascii_alphanumeric()
                    && lower.as_bytes()[pos - 1] != b'_';
            let after_pos = pos + tbl.len();
            let after_ok = after_pos >= lower.len()
                || !lower.as_bytes()[after_pos].is_ascii_alphanumeric()
                    && lower.as_bytes()[after_pos] != b'_';
            if before_ok && after_ok {
                return true;
            }
        }
    }
    false
}

fn has_outer_order_by(sql: &str) -> bool {
    // Track parenthesis depth so `ORDER BY` inside subqueries or window specs
    // does not force strict ordering on an unordered outer query.
    let mut depth = 0usize;
    let mut outer = String::with_capacity(sql.len());
    let mut in_single = false;
    let mut chars = sql.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                } else {
                    in_single = false;
                }
            }
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => outer.push(ch.to_ascii_lowercase()),
            _ => {}
        }
    }
    let words: Vec<&str> = outer.split_whitespace().collect();
    words.windows(2).any(|w| w[0] == "order" && w[1] == "by")
}

fn make_column_formatter<'a>(array: &'a dyn Array) -> Box<dyn Fn(usize) -> String + 'a> {
    match array.data_type() {
        DataType::Float16 => {
            let arr = array.as_any().downcast_ref::<Float16Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v.to_f32() == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        DataType::Float32 => {
            let arr = array.as_any().downcast_ref::<Float32Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        DataType::Float64 => {
            let arr = array.as_any().downcast_ref::<Float64Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        _ => {
            let opts = FormatOptions::default().with_null("<NULL>");
            let formatter =
                ArrayFormatter::try_new(array, &opts).expect("build Arrow ArrayFormatter");
            Box::new(move |i| formatter.value(i).to_string())
        }
    }
}

async fn execute_canonical(
    ctx: &SessionContext,
    sql: &str,
) -> Result<(Vec<(String, DataType)>, Vec<Vec<String>>), String> {
    let df = ctx.sql(sql).await.map_err(|e| e.to_string())?;
    let schema: Vec<(String, DataType)> = df
        .schema()
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect();
    let batches = df.collect().await.map_err(|e| e.to_string())?;
    let mut rows = Vec::new();
    for batch in &batches {
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| make_column_formatter(c.as_ref()))
            .collect();
        for row_idx in 0..batch.num_rows() {
            rows.push(formatters.iter().map(|fmt| fmt(row_idx)).collect());
        }
    }
    Ok((schema, rows))
}

fn load_slt_script(df_dir: &Path, rel_path: &str) -> (String, String) {
    let git_rel = format!("datafusion/sqllogictest/test_files/{rel_path}");
    let requested_ref = std::env::var("PAR1_DATAFUSION_REF")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let use_worktree = requested_ref
        .as_deref()
        .is_some_and(|r| r.eq_ignore_ascii_case("worktree"));

    if !use_worktree {
        let git_ref = requested_ref.as_deref().unwrap_or(DEFAULT_DATAFUSION_REF);
        let spec = format!("{git_ref}:{git_rel}");
        let output = Command::new("git")
            .arg("-C")
            .arg(df_dir)
            .arg("show")
            .arg(&spec)
            .output();
        if let Ok(out) = output
            && out.status.success()
        {
            let script = String::from_utf8(out.stdout)
                .unwrap_or_else(|e| panic!("invalid UTF-8 in {spec}: {e}"));
            return (script, spec);
        }
        assert!(
            requested_ref.is_none(),
            "PAR1_DATAFUSION_REF={git_ref:?} could not read {spec} in {}",
            df_dir.display()
        );
    }

    let slt_path = df_dir.join(&git_rel);
    assert!(
        slt_path.is_file(),
        "upstream SLT file not found: {}",
        slt_path.display()
    );
    let script = std::fs::read_to_string(&slt_path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", slt_path.display()));
    (script, slt_path.display().to_string())
}

async fn run_slt_file(rel_path: &str) -> RunStats {
    let df_dir = resolve_datafusion_dir();
    let pq_testing_dir = resolve_parquet_testing_dir(&df_dir);
    let (script, source_label) = load_slt_script(&df_dir, rel_path);

    let ref_tmp = TempDir::new().expect("create ref TempDir");
    let cand_tmp = TempDir::new().expect("create cand TempDir");
    let ref_scratch = ref_tmp.path().join("scratch");
    let cand_scratch = cand_tmp.path().join("scratch");
    std::fs::create_dir_all(&ref_scratch).expect("create ref scratch dir");
    std::fs::create_dir_all(&cand_scratch).expect("create cand scratch dir");

    let ref_ctx = build_session(false, false);
    let cand_ctx = build_session(true, true);

    let records = parse_with_name::<AnyColumnType>(&script, source_label.as_str())
        .unwrap_or_else(|e| panic!("failed to parse {source_label}: {e}"));

    let mut default_sort_mode = SortMode::NoSort;
    let mut skipped_tables: HashSet<String> = HashSet::new();
    let mut stats = RunStats::default();

    for record in records {
        match record {
            Record::Control(Control::SortMode(mode)) => {
                default_sort_mode = mode;
            }
            Record::Statement {
                loc,
                conditions,
                sql,
                expected,
                ..
            } => {
                if !conditions_allow(&conditions) {
                    stats.skipped_condition += 1;
                    continue;
                }
                if let Some(dropped) = extract_dropped_table_name(&sql)
                    && skipped_tables.remove(&dropped)
                {
                    stats.skipped_missing_fixture += 1;
                    continue;
                }
                if unsupported_feature_reason(&sql).is_some() {
                    if let Some(tbl) = extract_created_table_name(&sql) {
                        skipped_tables.insert(tbl);
                    }
                    stats.skipped_unsupported += 1;
                    continue;
                }
                if sql_references_skipped_table(&sql, &skipped_tables) {
                    if let Some(tbl) = extract_created_table_name(&sql) {
                        skipped_tables.insert(tbl);
                    }
                    stats.skipped_missing_fixture += 1;
                    continue;
                }

                let (ref_sql, ref_missing) =
                    rewrite_sql_paths(&sql, &ref_scratch, &df_dir, &pq_testing_dir);
                let (cand_sql, cand_missing) =
                    rewrite_sql_paths(&sql, &cand_scratch, &df_dir, &pq_testing_dir);
                if ref_missing || cand_missing {
                    if let Some(tbl) = extract_created_table_name(&sql) {
                        skipped_tables.insert(tbl);
                    }
                    stats.skipped_missing_fixture += 1;
                    continue;
                }

                let ref_res = execute_canonical(&ref_ctx, &ref_sql).await;
                let cand_res = execute_canonical(&cand_ctx, &cand_sql).await;

                match expected {
                    StatementExpect::Ok | StatementExpect::Count(_) => {
                        assert!(
                            ref_res.is_ok(),
                            "{rel_path}:{loc}: reference statement failed:\n  SQL: {ref_sql}\n  err: {:?}",
                            ref_res.err()
                        );
                        assert!(
                            cand_res.is_ok(),
                            "{rel_path}:{loc}: candidate statement failed:\n  SQL: {cand_sql}\n  err: {:?}",
                            cand_res.err()
                        );
                    }
                    StatementExpect::Error(_) => {
                        assert_eq!(
                            ref_res.is_err(),
                            cand_res.is_err(),
                            "{rel_path}:{loc}: statement error parity mismatch:\n  SQL: {sql}\n  ref={ref_res:?}\n  cand={cand_res:?}"
                        );
                    }
                }
                stats.statements_run += 1;
            }
            Record::Query {
                loc,
                conditions,
                sql,
                expected,
                ..
            } => {
                if !conditions_allow(&conditions) {
                    stats.skipped_condition += 1;
                    continue;
                }
                if is_explain_query(&sql) {
                    stats.skipped_explain += 1;
                    continue;
                }
                if unsupported_feature_reason(&sql).is_some() {
                    stats.skipped_unsupported += 1;
                    continue;
                }
                if sql_references_skipped_table(&sql, &skipped_tables) {
                    stats.skipped_missing_fixture += 1;
                    continue;
                }

                let (ref_sql, ref_missing) =
                    rewrite_sql_paths(&sql, &ref_scratch, &df_dir, &pq_testing_dir);
                let (cand_sql, cand_missing) =
                    rewrite_sql_paths(&sql, &cand_scratch, &df_dir, &pq_testing_dir);
                if ref_missing || cand_missing {
                    stats.skipped_missing_fixture += 1;
                    continue;
                }

                let ref_res = execute_canonical(&ref_ctx, &ref_sql).await;
                let cand_res = execute_canonical(&cand_ctx, &cand_sql).await;

                match expected {
                    QueryExpect::Error(_) => {
                        assert_eq!(
                            ref_res.is_err(),
                            cand_res.is_err(),
                            "{rel_path}:{loc}: query error parity mismatch:\n  SQL: {sql}\n  ref={ref_res:?}\n  cand={cand_res:?}"
                        );
                    }
                    QueryExpect::Results { sort_mode, .. } => {
                        let (ref_schema, mut ref_rows) = ref_res.unwrap_or_else(|e| {
                            panic!("{rel_path}:{loc}: reference query failed:\n  SQL: {ref_sql}\n  err: {e}")
                        });
                        let (cand_schema, mut cand_rows) = cand_res.unwrap_or_else(|e| {
                            panic!("{rel_path}:{loc}: candidate query failed:\n  SQL: {cand_sql}\n  err: {e}")
                        });

                        assert_eq!(
                            ref_schema, cand_schema,
                            "{rel_path}:{loc}: schema mismatch for SQL:\n  {sql}"
                        );

                        let effective_sort = sort_mode.unwrap_or(default_sort_mode);
                        match effective_sort {
                            SortMode::NoSort if has_outer_order_by(&sql) => {
                                assert_eq!(
                                    ref_rows, cand_rows,
                                    "{rel_path}:{loc}: ordered output mismatch for SQL:\n  {sql}"
                                );
                            }
                            SortMode::NoSort | SortMode::RowSort => {
                                ref_rows.sort();
                                cand_rows.sort();
                                assert_eq!(
                                    ref_rows, cand_rows,
                                    "{rel_path}:{loc}: unordered row mismatch for SQL:\n  {sql}"
                                );
                            }
                            SortMode::ValueSort => {
                                let mut ref_vals: Vec<String> =
                                    ref_rows.into_iter().flatten().collect();
                                let mut cand_vals: Vec<String> =
                                    cand_rows.into_iter().flatten().collect();
                                ref_vals.sort();
                                cand_vals.sort();
                                assert_eq!(
                                    ref_vals, cand_vals,
                                    "{rel_path}:{loc}: value-sorted output mismatch for SQL:\n  {sql}"
                                );
                            }
                        }
                    }
                }
                stats.queries_run += 1;
            }
            _ => {}
        }
    }

    assert!(
        stats.statements_run + stats.queries_run > 0,
        "{rel_path}: executed zero records (stats={stats:?})"
    );
    eprintln!(
        "[slt] {rel_path}: statements={}, queries={}, skipped_explain={}, skipped_unsupported={}, skipped_missing_fixture={}",
        stats.statements_run,
        stats.queries_run,
        stats.skipped_explain,
        stats.skipped_unsupported,
        stats.skipped_missing_fixture,
    );
    stats
}

#[tokio::test]
#[ignore = "requires local DataFusion checkout at PAR1_DATAFUSION_DIR"]
async fn slt_parquet() {
    run_slt_file("parquet.slt").await;
}

#[tokio::test]
#[ignore = "requires local DataFusion checkout at PAR1_DATAFUSION_DIR"]
async fn slt_parquet_filter_pushdown() {
    run_slt_file("parquet_filter_pushdown.slt").await;
}

#[tokio::test]
#[ignore = "requires local DataFusion checkout at PAR1_DATAFUSION_DIR"]
async fn slt_copy() {
    run_slt_file("copy.slt").await;
}

#[tokio::test]
#[ignore = "requires local DataFusion checkout at PAR1_DATAFUSION_DIR"]
async fn slt_parquet_sorted_statistics() {
    run_slt_file("parquet_sorted_statistics.slt").await;
}

#[tokio::test]
#[ignore = "requires local DataFusion checkout at PAR1_DATAFUSION_DIR and PAR1_SLT_FILES"]
async fn slt_extra_files() {
    let raw = std::env::var("PAR1_SLT_FILES").unwrap_or_default();
    let files: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    for file in files {
        run_slt_file(file).await;
    }
}
