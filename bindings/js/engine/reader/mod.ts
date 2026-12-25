import {
  ParquetError,
  type ColumnBatch,
  type InferReadRow,
  type MaterializeOptions,
  type Schema,
  type TypedSchema,
} from "@par1/core";
import {
  MATERIALIZE_OPTION_KEYS,
  freezeSchema,
  pickOptionKeys,
  raceWithAbort,
  snapshotOptionKeys,
  throwIfAborted,
  toParquetError,
} from "@par1/core/internal";
import { requireReaderAddon } from "#native-reader";
import { wrapAsyncFile, wrapSyncFile } from "./file.js";
import {
  OPEN_OPTION_KEYS,
  READ_PARQUET_OPTION_KEYS,
  READ_PARQUET_ROWS_OPTION_KEYS,
  SCAN_OPTION_KEYS,
  SYNC_OPEN_OPTION_KEYS,
  normalizeInput,
  serializeOpenOptions,
} from "./options.js";
import { openRemoteSource } from "./remote.js";
import type {
  FileMetadata,
  OpenOptions,
  ParquetFile,
  ParquetInput,
  ReadParquetOptions,
  ReadParquetRowsOptions,
  ScanOptions,
  SyncOpenOptions,
  SyncParquetFile,
} from "./types.js";

type OpenOptionsWithoutSchema = Omit<OpenOptions, "schemaHint" | "requestedSchema">;

type TypedReadParquetRowsOptions = OpenOptionsWithoutSchema &
  Omit<ScanOptions, "columns" | "virtualColumns"> &
  MaterializeOptions & {
    readonly schemaHint?: undefined;
    readonly requestedSchema: TypedSchema<any>;
    readonly columns?: undefined;
    readonly virtualColumns?: undefined;
  };

/**
 * Opens a file once for independent scans that share its footer. Strings are local
 * paths. A URL object can also refer to an HTTP or HTTPS source.
 *
 * A typed `requestedSchema` determines the row type when a scan omits `columns` and
 * `virtualColumns`. An `await using` scope closes the file. Scans created in that
 * scope can continue reading after it ends.
 *
 * @example
 * ```ts
 * import { p } from "@par1/par1/reader";
 *
 * await using file = await p.openParquet("events.parquet");
 * for await (const batch of file.scan({ columns: ["id"] })) {
 *   console.log(batch.numRows, batch.column("id").at(0));
 * }
 * ```
 */
export async function openParquet<S extends TypedSchema<any>>(
  input: ParquetInput,
  options: OpenOptionsWithoutSchema & {
    readonly schemaHint?: undefined;
    readonly requestedSchema: S;
  },
): Promise<ParquetFile<S>>;
/**
 * Opens a file for repeated scans with the schema determined at runtime.
 * An `await using` scope closes the file. Existing scans remain usable.
 */
export async function openParquet(
  input: ParquetInput,
  options?: OpenOptions,
): Promise<ParquetFile>;
export async function openParquet(
  input: ParquetInput,
  options?: OpenOptions,
): Promise<ParquetFile> {
  const snapped = snapshotOptionKeys<OpenOptions>(options, OPEN_OPTION_KEYS, "openParquet()");
  const addon = requireReaderAddon();
  const signal = snapped?.signal;
  throwIfAborted(signal);

  const resolved = normalizeInput(input);
  try {
    if (resolved.kind === "path" || resolved.kind === "buffer") {
      const pending =
        resolved.kind === "path"
          ? addon.openFilePath(resolved.path, serializeOpenOptions(snapped))
          : addon.openFileBuffer(resolved.data, serializeOpenOptions(snapped));
      const handle = await raceWithAbort(pending, signal).catch((err) => {
        void pending.then(
          (late) => late.close(),
          () => {},
        );
        throw err;
      });
      return wrapAsyncFile(handle, undefined, snapped?.ioHints);
    }

    const handle = await openRemoteSource(resolved.source, snapped);
    return wrapAsyncFile(handle, resolved.source, snapped?.ioHints);
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Opens a complete file in memory on the calling thread. A typed `requestedSchema`
 * carries through to scans without column or virtual column overrides. The file
 * supports `using`.
 */
export function openParquetSync<S extends TypedSchema<any>>(
  input: Uint8Array,
  options: Omit<OpenOptionsWithoutSchema, "signal"> & {
    readonly schemaHint?: undefined;
    readonly requestedSchema: S;
  },
): SyncParquetFile<S>;
/**
 * Opens a byte array synchronously. Scans use the runtime schema and retain their
 * own access to the input after the file closes.
 */
export function openParquetSync(
  input: Uint8Array,
  options?: SyncOpenOptions,
): SyncParquetFile;
export function openParquetSync(
  input: Uint8Array,
  options?: SyncOpenOptions,
): SyncParquetFile {
  const snapped = snapshotOptionKeys<SyncOpenOptions>(
    options,
    SYNC_OPEN_OPTION_KEYS,
    "openParquetSync()",
  );
  const addon = requireReaderAddon();
  if (!(input instanceof Uint8Array)) {
    throw new ParquetError("invalid-input", "openParquetSync requires a Uint8Array");
  }

  try {
    const handle = addon.openFileBufferSync(input, serializeOpenOptions(snapped));
    return wrapSyncFile(handle);
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Reads file counts, the logical schema and row group summaries without decoding
 * data pages. For subsequent scans, {@link openParquet} keeps the parsed footer
 * available.
 */
export async function readMetadata(
  input: ParquetInput,
  options?: OpenOptions,
): Promise<FileMetadata> {
  const snapped = snapshotOptionKeys<OpenOptions>(options, OPEN_OPTION_KEYS, "readMetadata()");
  const addon = requireReaderAddon();
  const signal = snapped?.signal;
  throwIfAborted(signal);

  const resolved = normalizeInput(input);
  try {
    if (resolved.kind === "path") {
      const meta = await raceWithAbort(
        addon.readMetadataPath(resolved.path, serializeOpenOptions(snapped)),
        signal,
      );
      freezeSchema(meta.schema);
      return meta;
    }

    if (resolved.kind === "buffer") {
      // Borrow the JS Uint8Array directly to copy only the footer bytes instead
      // of duplicating the entire file buffer on the main thread.
      const meta = addon.readMetadataBufferSync(resolved.data, serializeOpenOptions(snapped));
      freezeSchema(meta.schema);
      return meta;
    }

    const handle = await openRemoteSource(resolved.source, snapped);
    try {
      const meta = handle.metadata();
      freezeSchema(meta.schema);
      return meta;
    } finally {
      handle.close();
    }
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Reads metadata directly from an in-memory file on the calling thread. No scan is
 * created.
 */
export function readMetadataSync(
  input: Uint8Array,
  options?: SyncOpenOptions,
): FileMetadata {
  const snapped = snapshotOptionKeys<SyncOpenOptions>(
    options,
    SYNC_OPEN_OPTION_KEYS,
    "readMetadataSync()",
  );
  const addon = requireReaderAddon();
  if (!(input instanceof Uint8Array)) {
    throw new ParquetError("invalid-input", "readMetadataSync requires a Uint8Array");
  }

  try {
    const meta = addon.readMetadataBufferSync(input, serializeOpenOptions(snapped));
    freezeSchema(meta.schema);
    return meta;
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Collects every matching batch in memory. For incremental consumption,
 * {@link openParquet} exposes an asynchronous scan.
 *
 * With a typed `requestedSchema` and no `columns` or `virtualColumns` override,
 * `rows()` and `toRows()` infer the requested fields.
 */
export async function readParquet<S extends TypedSchema<any>>(
  input: ParquetInput,
  options: OpenOptionsWithoutSchema &
    Omit<ScanOptions, "columns" | "virtualColumns"> & {
      readonly schemaHint?: undefined;
      readonly requestedSchema: S;
      readonly columns?: undefined;
      readonly virtualColumns?: undefined;
    },
): Promise<readonly ColumnBatch<S>[]>;
/**
 * Collects all matching batches. A projection, virtual columns or an untyped schema
 * gives each batch a runtime row shape.
 */
export async function readParquet(
  input: ParquetInput,
  options?: ReadParquetOptions,
): Promise<readonly ColumnBatch[]>;
export async function readParquet(
  input: ParquetInput,
  options?: ReadParquetOptions,
): Promise<readonly ColumnBatch[]> {
  const snapped = snapshotOptionKeys<ReadParquetOptions>(
    options,
    READ_PARQUET_OPTION_KEYS,
    "readParquet()",
  );
  const openOpts = pickOptionKeys<OpenOptions>(snapped, OPEN_OPTION_KEYS);
  const scanOpts = pickOptionKeys<ScanOptions>(snapped, SCAN_OPTION_KEYS);
  const file = await openParquet(input, openOpts);
  try {
    const scan = file.scan(scanOpts);
    const batches: ColumnBatch[] = [];

    try {
      for await (const batch of scan) {
        batches.push(batch);
      }
      return batches;
    } finally {
      await scan.close();
    }
  } finally {
    await file.close();
  }
}

/**
 * Collects all matching rows in a JavaScript array. A typed `requestedSchema`
 * validates the fields at open time and determines the row type when both `columns`
 * and `virtualColumns` are omitted. Conversion options refine that type.
 *
 * @example
 * ```ts
 * import { p } from "@par1/par1/reader";
 *
 * const events = p.schema({ id: p.int64(), score: p.int32() });
 * const rows = await p.readParquetRows("events.parquet", {
 *   requestedSchema: events,
 *   filter: p.col("score").ge(90),
 *   int64: "string",
 * });
 * // Each row has a string id and a numeric score.
 * ```
 */
export async function readParquetRows<const TOpts extends TypedReadParquetRowsOptions>(
  input: ParquetInput,
  options: TOpts,
): Promise<
  (TOpts extends { readonly requestedSchema: infer S extends Schema }
    ? InferReadRow<S, Pick<TOpts, keyof TOpts & keyof MaterializeOptions>>
    : never)[]
>;
/**
 * Collects rows as `Record<string, unknown>[]` when the schema is dynamic.
 * Specifying `columns` or `virtualColumns` selects this overload even with a typed
 * `requestedSchema`.
 */
export async function readParquetRows(
  input: ParquetInput,
  options?: ReadParquetRowsOptions,
): Promise<Record<string, unknown>[]>;
export async function readParquetRows(
  input: ParquetInput,
  options?: ReadParquetRowsOptions,
): Promise<Record<string, unknown>[]> {
  const snapped = snapshotOptionKeys<ReadParquetRowsOptions>(
    options,
    READ_PARQUET_ROWS_OPTION_KEYS,
    "readParquetRows()",
  );
  const openOpts = pickOptionKeys<OpenOptions>(snapped, OPEN_OPTION_KEYS);
  const scanOpts = pickOptionKeys<ScanOptions>(snapped, SCAN_OPTION_KEYS);
  const materializeOptions = pickOptionKeys<MaterializeOptions>(snapped, MATERIALIZE_OPTION_KEYS);
  const file = await openParquet(input, openOpts);
  try {
    const scan = file.scan(scanOpts);
    const rows: Record<string, unknown>[] = [];

    try {
      for await (const batch of scan) {
        const objs = batch.toRows(materializeOptions);
        for (let i = 0; i < objs.length; i += 1) {
          rows.push(objs[i]!);
        }
      }

      return rows;
    } finally {
      await scan.close();
    }
  } finally {
    await file.close();
  }
}
