//! Parquet read planning, metadata caching, pruning, filter lowering, and
//! morsel-driven scanning for DataFusion.

pub(crate) mod cast;
pub(crate) mod filter;
pub(crate) mod metadata;
pub(crate) mod metrics;
pub(crate) mod morsel;
pub(crate) mod pruning;
pub(crate) mod schema;
pub(crate) mod source;
pub(crate) mod stats;

use std::collections::HashSet;
use std::sync::Arc;

use arrow_schema::{Schema, SchemaRef};
use datafusion_common::{DataFusionError, Result};
use datafusion_common_runtime::SpawnedTask;
use datafusion_datasource::TableSchema;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_format::{FileMeta, ensure_unique_field_names};
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_session::Session;
use futures::{StreamExt, TryStreamExt};
use object_store::{ObjectMeta, ObjectStore};

use crate::options::{Par1Options, strip_non_extension_metadata};
use schema::mark_partially_present_fields_nullable;

pub use metadata::{Par1FileMetadata, load_metadata};
pub use metrics::Par1FileMetrics;
pub use pruning::Par1PruningStatistics;
pub use source::Par1Source;
pub use stats::{ordering_from_prepared_metadata, statistics_from_prepared_metadata};

const _: () = {
    crate::assert_send_sync_clone::<Par1FileMetadata>();
    crate::assert_send_sync_clone::<Par1FileMetrics>();
    crate::assert_send_sync_clone::<Par1Source>();
};

pub(crate) async fn infer_schema(
    options: &Par1Options,
    state: &dyn Session,
    store: &Arc<dyn ObjectStore>,
    objects: &[ObjectMeta],
) -> Result<SchemaRef> {
    if objects.is_empty() {
        return Ok(Arc::new(Schema::empty()));
    }

    let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
    let concurrency = state
        .config_options()
        .execution
        .meta_fetch_concurrency
        .get();

    let opts = options.clone();

    let mut located_schemas: Vec<(object_store::path::Path, Schema)> =
        futures::stream::iter(objects)
            .map(|object| {
                let store = Arc::clone(store);
                let cache = Arc::clone(&cache);
                let opts = opts.clone();
                async move {
                    let prepared = load_metadata(store, object, &opts, Some(&cache), false).await?;
                    Ok::<_, DataFusionError>((
                        object.location.clone(),
                        prepared.arrow_schema().as_ref().clone(),
                    ))
                }
            })
            .boxed()
            .buffer_unordered(concurrency)
            .try_collect()
            .await?;

    // Sort by path so field order is deterministic across object stores.
    located_schemas.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));

    let mut seen = HashSet::new();
    for (location, schema) in &located_schemas {
        ensure_unique_field_names(schema, &mut seen).map_err(|err| {
            DataFusionError::Context(
                format!("Error when processing Parquet file {location}"),
                Box::new(err),
            )
        })?;
    }
    drop(seen);

    let schemas: Vec<Schema> = located_schemas
        .into_iter()
        .map(|(_, schema)| {
            if options.skip_metadata() {
                strip_non_extension_metadata(&schema)
            } else {
                schema
            }
        })
        .collect();

    let source_schemas = schemas.clone();
    let merged = Schema::try_merge(schemas)?;
    let merged = mark_partially_present_fields_nullable(merged, &source_schemas);
    Ok(Arc::new(merged))
}

pub(crate) async fn infer_stats_and_ordering(
    options: &Par1Options,
    state: &dyn Session,
    store: &Arc<dyn ObjectStore>,
    table_schema: SchemaRef,
    object: &ObjectMeta,
) -> Result<FileMeta> {
    let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
    let store = Arc::clone(store);
    let object = object.clone();
    let options = options.clone();
    let fetch = async move {
        let prepared = load_metadata(store, &object, &options, Some(&cache), false).await?;
        let statistics = statistics_from_prepared_metadata(&prepared, &table_schema, &options)?;
        let ordering = ordering_from_prepared_metadata(&prepared, &table_schema);
        Ok::<_, DataFusionError>(FileMeta::new(statistics).with_ordering(ordering))
    };

    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            SpawnedTask::spawn(fetch)
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?
        }
        _ => fetch.await,
    }
}

pub(crate) fn attach_metadata_cache(
    state: &dyn Session,
    mut conf: FileScanConfig,
) -> FileScanConfig {
    if let Some(par1_source) = conf.file_source().downcast_ref::<Par1Source>()
        && par1_source.file_metadata_cache().is_none()
    {
        let cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        conf.file_source = Arc::new(par1_source.clone().with_file_metadata_cache(cache));
    }

    conf
}

pub(crate) fn default_file_source(
    table_schema: TableSchema,
    options: Par1Options,
) -> Arc<dyn FileSource> {
    Arc::new(Par1Source::new(table_schema, options))
}
