//! Session registration and explicit DataFrame operations.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use async_trait::async_trait;
use datafusion::dataframe::DataFrame;
use datafusion::datasource::file_format::format_as_file_type;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::datasource::provider::DefaultTableFactory;
use datafusion::execution::SessionState;
use datafusion::prelude::SessionContext;
use datafusion_common::{Result, TableReference, not_impl_err};
use datafusion_expr::dml::InsertOp;
use datafusion_expr::{LogicalPlanBuilder, SortExpr};

use crate::format::{Par1Format, Par1FormatFactory};
use crate::options::Par1Options;

/// Selects par1 for subsequent Parquet statements in this session.
///
/// Replaces the registered Parquet format and enables row filter pushdown
/// and adaptive filter reordering in the session. Other session defaults
/// are preserved. SQL `SET` affects formats created after the change.
/// See [`Par1Options`] for the interaction with table settings.
///
/// Use [`register_par1_with_factory`] and [`Par1FormatFactory::new`] to
/// inherit session settings without changing either filter flag.
///
/// SQL external tables and [`ListingTable`] queries consult DataFusion's
/// [`FileStatisticsCache`](datafusion_execution::cache::cache_manager::FileStatisticsCache)
/// before calling [`Par1Format`] for file statistics and ordering. Because
/// that cache validates only `size`, `last_modified`, and schema fingerprint
/// (not `e_tag` or `version`), workloads that replace objects in place with
/// identical size and `last_modified` timestamps should invalidate it or set
/// [`CacheManagerConfig::with_file_statistics_cache_limit`](datafusion_execution::cache::cache_manager::CacheManagerConfig::with_file_statistics_cache_limit)
/// to `0`.
pub fn register_par1(state: &mut SessionState) -> Result<()> {
    let parquet_opts = &mut state.config_mut().options_mut().execution.parquet;
    parquet_opts.pushdown_filters = true;
    parquet_opts.reorder_filters = true;
    register_par1_with_factory(state, Par1FormatFactory::new())
}

/// Uses fixed base options for new formats without changing session settings.
/// Statement options still apply. See [`Par1FormatFactory::with_options`].
pub fn register_par1_with_options(state: &mut SessionState, options: Par1Options) -> Result<()> {
    register_par1_with_factory(state, Par1FormatFactory::with_options(options))
}

/// Replaces the Parquet format without changing the session configuration.
///
/// Installs [`DefaultTableFactory`] for `STORED AS PARQUET` when no table
/// factory is registered. Existing tables keep their providers.
pub fn register_par1_with_factory(
    state: &mut SessionState,
    factory: Par1FormatFactory,
) -> Result<()> {
    state.register_file_format(Arc::new(factory), true)?;
    state
        .table_factories_mut()
        .entry("PARQUET".to_string())
        .or_insert_with(|| Arc::new(DefaultTableFactory::new()));
    Ok(())
}

/// Extension methods on DataFusion's [`SessionState`] for registering `par1`.
pub trait Par1SessionStateExt {
    /// Calls [`register_par1`], enabling pushdown and filter reordering.
    fn register_par1(&mut self) -> Result<()>;

    /// Registers `par1` as the `"parquet"` format with explicit [`Par1Options`].
    fn register_par1_with_options(&mut self, options: Par1Options) -> Result<()>;
}

impl Par1SessionStateExt for SessionState {
    fn register_par1(&mut self) -> Result<()> {
        register_par1(self)
    }

    fn register_par1_with_options(&mut self, options: Par1Options) -> Result<()> {
        register_par1_with_options(self, options)
    }
}

/// Choose par1 for a session or read a specific table with [`Par1Format`].
///
/// For SQL, call [`Self::register_par1`] before creating tables. For a
/// single table, [`Self::read_par1`] and [`Self::register_par1_table`]
/// build a [`ListingTable`] directly from the supplied options. They work
/// independently of the format registry and require the `reader` feature.
///
/// ```no_run
/// # #[cfg(feature = "reader")]
/// # async fn read() -> par1_datafusion::datafusion::common::Result<()> {
/// use par1_datafusion::{Par1Options, Par1SessionContextExt};
/// use par1_datafusion::datafusion::prelude::{SessionContext, col, lit};
///
/// let ctx = SessionContext::new();
/// let events = ctx.read_par1("events.parquet", Par1Options::new()).await?;
/// let batches = events.filter(col("id").gt(lit(10_i64)))?.collect().await?;
/// # Ok(())
/// # }
/// # fn main() {}
/// ```
#[async_trait]
pub trait Par1SessionContextExt {
    /// Calls [`register_par1`], enabling pushdown and filter reordering.
    fn register_par1(&self) -> Result<()>;

    /// Registers `par1` as the `"parquet"` format on this context with explicit
    /// [`Par1Options`].
    fn register_par1_with_options(&self, options: Par1Options) -> Result<()>;

    /// Registers an explicit [`Par1FormatFactory`] on this context.
    fn register_par1_with_factory(&self, factory: Par1FormatFactory) -> Result<()>;

    /// Creates a [`DataFrame`] reading Parquet file(s) at `table_path` via
    /// [`Par1Format`].
    async fn read_par1(&self, table_path: &str, options: Par1Options) -> Result<DataFrame>;

    /// Registers Parquet file(s) at `table_path` as a named table backed by
    /// [`Par1Format`].
    async fn register_par1_table(
        &self,
        table_ref: impl Into<TableReference> + Send,
        table_path: &str,
        options: Par1Options,
    ) -> Result<()>;
}

#[async_trait]
impl Par1SessionContextExt for SessionContext {
    fn register_par1(&self) -> Result<()> {
        register_par1(&mut self.state_ref().write())
    }

    fn register_par1_with_options(&self, options: Par1Options) -> Result<()> {
        register_par1_with_options(&mut self.state_ref().write(), options)
    }

    fn register_par1_with_factory(&self, factory: Par1FormatFactory) -> Result<()> {
        register_par1_with_factory(&mut self.state_ref().write(), factory)
    }

    async fn read_par1(&self, table_path: &str, options: Par1Options) -> Result<DataFrame> {
        let table = build_listing_table(self, table_path, options).await?;
        self.read_table(table)
    }

    async fn register_par1_table(
        &self,
        table_ref: impl Into<TableReference> + Send,
        table_path: &str,
        options: Par1Options,
    ) -> Result<()> {
        let table = build_listing_table(self, table_path, options).await?;
        self.register_table(table_ref, table)?;
        Ok(())
    }
}

async fn build_listing_table(
    ctx: &SessionContext,
    table_path: &str,
    options: Par1Options,
) -> Result<Arc<ListingTable>> {
    let state = ctx.state();
    let table_url = ListingTableUrl::parse(table_path)?;
    let format = Arc::new(Par1Format::with_options(options));

    let listing_options = ListingOptions::new(format).with_file_extension(".parquet");
    let config = ListingTableConfig::new(table_url)
        .with_listing_options(listing_options)
        .infer_schema(&state)
        .await?;

    Ok(Arc::new(ListingTable::try_new(config)?))
}

/// Output layout and ordering for [`Par1DataFrameExt::write_par1`].
///
/// Use this to request a single file, partition a directory by column
/// values, or sort rows before writing. The separate [`Par1Options`]
/// argument controls how the writer encodes each Parquet file, including
/// compression and row group size.
#[derive(Debug, Clone)]
pub struct Par1DataFrameWriteOptions {
    insert_op: InsertOp,
    single_file_output: Option<bool>,
    partition_by: Vec<String>,
    sort_by: Vec<SortExpr>,
}

const _: () = crate::assert_send_sync_clone::<Par1DataFrameWriteOptions>();

impl Default for Par1DataFrameWriteOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl Par1DataFrameWriteOptions {
    /// Creates default write options (`InsertOp::Append`, automatic single/multi
    /// file selection, no partitioning or sorting).
    #[must_use]
    pub fn new() -> Self {
        Self {
            insert_op: InsertOp::Append,
            single_file_output: None,
            partition_by: Vec::new(),
            sort_by: Vec::new(),
        }
    }

    /// Sets the insert operation (currently only [`InsertOp::Append`] is
    /// supported).
    #[must_use]
    pub fn with_insert_operation(mut self, insert_op: InsertOp) -> Self {
        self.insert_op = insert_op;
        self
    }

    /// Forces single-file (`true`) or directory (`false`) output.
    #[must_use]
    pub fn with_single_file_output(mut self, single_file_output: bool) -> Self {
        self.single_file_output = Some(single_file_output);
        self
    }

    /// Sets Hive-style partition columns by name.
    #[must_use]
    pub fn with_partition_by(mut self, partition_by: Vec<String>) -> Self {
        self.partition_by = partition_by;
        self
    }

    /// Sets sort expressions applied before writing output.
    #[must_use]
    pub fn with_sort_by(mut self, sort_by: Vec<SortExpr>) -> Self {
        self.sort_by = sort_by;
        self
    }

    fn build_sink_options(&self) -> HashMap<String, String> {
        let mut out = HashMap::new();
        if let Some(single) = self.single_file_output {
            out.insert("single_file_output".to_string(), single.to_string());
        }

        out
    }
}

/// Writes a [`DataFrame`] as Parquet through par1 (requires `writer`).
///
/// ```no_run
/// # #[cfg(all(feature = "reader", feature = "writer"))]
/// # async fn export() -> par1_datafusion::datafusion::common::Result<()> {
/// use par1_datafusion::datafusion::prelude::SessionContext;
/// use par1_datafusion::{
///     Par1DataFrameExt, Par1DataFrameWriteOptions, Par1Options, Par1SessionContextExt,
/// };
///
/// let ctx = SessionContext::new();
/// let events = ctx.read_par1("events.parquet", Par1Options::new()).await?;
/// let layout = Par1DataFrameWriteOptions::new().with_single_file_output(true);
/// let result = events.write_par1("copy.parquet", layout, None).await?;
/// # Ok(())
/// # }
/// # fn main() {}
/// ```
#[async_trait]
pub trait Par1DataFrameExt {
    /// Executes an append write and returns DataFusion's row count batches.
    ///
    /// Explicit `writer_options` take precedence. With `None`, this uses
    /// the session's registered [`Par1FormatFactory`] if available and
    /// [`Par1Options::default`] otherwise.
    async fn write_par1(
        self,
        path: &str,
        options: Par1DataFrameWriteOptions,
        writer_options: Option<Par1Options>,
    ) -> Result<Vec<RecordBatch>>;
}

#[async_trait]
impl Par1DataFrameExt for DataFrame {
    async fn write_par1(
        self,
        path: &str,
        options: Par1DataFrameWriteOptions,
        writer_options: Option<Par1Options>,
    ) -> Result<Vec<RecordBatch>> {
        if options.insert_op != InsertOp::Append {
            return not_impl_err!(
                "{} is not implemented for DataFrame::write_par1.",
                options.insert_op
            );
        }

        let (session_state, mut plan) = self.into_parts();
        let factory = match writer_options {
            Some(opts) => Arc::new(Par1FormatFactory::with_options(opts)),
            None => session_state
                .get_file_format_factory("parquet")
                .and_then(|f| f.downcast_ref::<Par1FormatFactory>().cloned())
                .map_or_else(
                    || Arc::new(Par1FormatFactory::with_options(Par1Options::default())),
                    Arc::new,
                ),
        };

        let file_type = format_as_file_type(factory);
        let copy_options = options.build_sink_options();
        if !options.sort_by.is_empty() {
            plan = LogicalPlanBuilder::from(plan)
                .sort(options.sort_by)?
                .build()?;
        }

        let copy_plan = LogicalPlanBuilder::copy_to(
            plan,
            path.to_string(),
            file_type,
            copy_options,
            options.partition_by,
        )?
        .build()?;

        DataFrame::new(session_state, copy_plan).collect().await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn register_par1_installs_file_format_and_parquet_table_factory() {
        let ctx = SessionContext::new();

        // Even if `datafusion`'s built-in `parquet` factory is pre-installed,
        // `Par1FormatFactory` is not yet registered.
        assert!(
            ctx.state()
                .get_file_format_factory("parquet")
                .and_then(|f| f.downcast_ref::<Par1FormatFactory>().map(|_| ()))
                .is_none()
        );

        // Also simulate a `datafusion` build without its `parquet` feature where
        // `"PARQUET"` is missing from `table_factories`.
        {
            let state_ref = ctx.state_ref();
            state_ref.write().table_factories_mut().remove("PARQUET");
        }
        assert!(!ctx.state().table_factories().contains_key("PARQUET"));

        ctx.register_par1().unwrap();

        let factory = ctx
            .state()
            .get_file_format_factory("parquet")
            .expect("parquet file format registered");

        assert!(factory.downcast_ref::<Par1FormatFactory>().is_some());
        assert!(ctx.state().table_factories().contains_key("PARQUET"));

        // Creating a format through the registered factory defaults to pushdown + reorder,
        // while honoring explicit SQL `OPTIONS (...)` overrides.
        let state = ctx.state();
        let default_fmt = factory.create(&state, &HashMap::new()).unwrap();
        let par1_fmt = default_fmt.downcast_ref::<Par1Format>().unwrap();
        assert!(par1_fmt.options().pushdown_filters());
        assert!(par1_fmt.options().reorder_filters());

        let mut overrides = HashMap::new();
        overrides.insert("format.pushdown_filters".to_string(), "false".to_string());
        let overridden_fmt = factory.create(&state, &overrides).unwrap();
        let par1_overridden = overridden_fmt.downcast_ref::<Par1Format>().unwrap();
        assert!(!par1_overridden.options().pushdown_filters());
        assert!(par1_overridden.options().reorder_filters());

        // Re-registering with custom options succeeds (`overwrite = true`).
        ctx.register_par1_with_options(Par1Options::new().with_pruning(false))
            .unwrap();
        let updated = ctx
            .state()
            .get_file_format_factory("parquet")
            .unwrap()
            .default();

        assert!(
            !updated
                .downcast_ref::<Par1Format>()
                .unwrap()
                .options()
                .pruning()
        );
    }

    #[test]
    fn session_state_ext_registers_cleanly() {
        let ctx = SessionContext::new();
        let mut state = ctx.state();
        state.register_par1().unwrap();
        assert!(state.get_file_format_factory("parquet").is_some());
        assert!(state.table_factories().contains_key("PARQUET"));
    }

    #[test]
    fn register_par1_inherits_session_config_and_honors_set_and_table_options() {
        let mut config = datafusion::execution::config::SessionConfig::new();
        config.options_mut().execution.parquet.binary_as_string = true;
        config.options_mut().execution.parquet.pruning = false;
        let ctx = SessionContext::new_with_config(config);

        ctx.register_par1().unwrap();

        let factory = ctx
            .state()
            .get_file_format_factory("parquet")
            .expect("parquet format registered");

        // Pre-configured SessionConfig options survive registration while
        // `pushdown_filters` and `reorder_filters` default to `true`.
        let fmt = factory.create(&ctx.state(), &HashMap::new()).unwrap();
        let opts = fmt.downcast_ref::<Par1Format>().unwrap().options();
        assert!(opts.table_options().global.binary_as_string);
        assert!(!opts.pruning());
        assert!(opts.pushdown_filters());
        assert!(opts.reorder_filters());

        // Runtime `SET datafusion.execution.parquet.*` mutations on SessionState
        // take effect for subsequently created table formats.
        {
            let state_ref = ctx.state_ref();
            let mut state = state_ref.write();
            state
                .config_mut()
                .options_mut()
                .execution
                .parquet
                .pushdown_filters = false;
            state
                .config_mut()
                .options_mut()
                .execution
                .parquet
                .bloom_filter_on_read = false;
        }
        let after_set = factory.create(&ctx.state(), &HashMap::new()).unwrap();
        let after_opts = after_set.downcast_ref::<Par1Format>().unwrap().options();
        assert!(!after_opts.pushdown_filters());
        assert!(!after_opts.bloom_filter_on_read());
        assert!(after_opts.table_options().global.binary_as_string);

        // Per-table SQL `OPTIONS (...)` still override session settings.
        let mut table_overrides = HashMap::new();
        table_overrides.insert("format.pushdown_filters".to_string(), "true".to_string());
        let overridden = factory.create(&ctx.state(), &table_overrides).unwrap();
        let overridden_opts = overridden.downcast_ref::<Par1Format>().unwrap().options();
        assert!(overridden_opts.pushdown_filters());
        assert!(!overridden_opts.bloom_filter_on_read());
    }
}
