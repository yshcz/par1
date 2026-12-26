import { ParquetError, type ColumnsOf, type Schema } from "@par1/core";
import {
  raceWithAbort,
  snapshotOptionKeys,
  snapshotSchema,
  throwIfAborted,
  toParquetError,
} from "@par1/core/internal";
import { requireWriterAddon } from "#native-writer";
import type { NativeParquetWriterHandle } from "../native/writer-types.js";
import { feedWriteData, iterPackedSyncData } from "./input.js";
import {
  BUFFER_WRITE_OPTION_KEYS,
  SYNC_WRITE_OPTION_KEYS,
  WRITE_OPTION_KEYS,
  resolveColumnChunkRows,
  resolveOutput,
  snapshotAndSerializeWriteOptions,
} from "./options.js";
import { createStreamSink } from "./sink.js";
import type {
  AsyncWriteSink,
  BufferWriteOptions,
  ParquetOutput,
  ParquetWriter,
  SyncWriteDataInput,
  SyncWriteOptions,
  WriteDataInput,
  WriteOptions,
  WriteResult,
} from "./types.js";
import { wrapWriterInternal, type WrappedWriter } from "./writer.js";

/**
 * Opens a destination for a sequence of writes. Opening a local path creates or
 * truncates the file. A Web stream stays locked until the writer releases it.
 *
 * The writer needs an explicit `close()` to finish the file. Leaving an
 * `await using` scope with an open writer aborts it. {@link withParquetWriter}
 * handles both outcomes automatically.
 */
export async function createParquetWriter<S extends Schema>(
  output: ParquetOutput,
  schema: S,
  options?: WriteOptions<ColumnsOf<S>>,
): Promise<ParquetWriter<S>> {
  const addon = requireWriterAddon();
  const parsed = snapshotAndSerializeWriteOptions(
    options as WriteOptions<string> | undefined,
    WRITE_OPTION_KEYS,
    "createParquetWriter()",
  );
  const signal = parsed.signal;
  throwIfAborted(signal);

  const resolved = resolveOutput(output);
  const serialized = parsed.serialized;
  const chunkRows = resolveColumnChunkRows(parsed.maxRowGroupRows);

  try {
    // Snapshot once before calling native code so both Rust IrSchema parsing and
    // JS packing observe the exact same immutable schema (even with getters).
    const frozenSchema = snapshotSchema(schema);

    if (resolved.kind === "path") {
      const pending = addon.createFileWriter(resolved.path, frozenSchema, serialized);
      const handle = await raceWithAbort(pending, signal).catch((err) => {
        void pending.then(
          (late) => late.abort(),
          () => {},
        );
        throw err;
      });

      return wrapWriterInternal(handle, frozenSchema, undefined, signal, chunkRows).writer;
    }

    // Validate schema/options with native addon before acquiring a WritableStream lock.
    const handle = addon.createChunkedWriter(frozenSchema, serialized);
    let sink: AsyncWriteSink;
    try {
      sink = resolved.kind === "stream" ? createStreamSink(resolved.stream) : resolved.sink;
    } catch (err) {
      handle.abort();
      throw err;
    }

    return wrapWriterInternal(handle, frozenSchema, sink, signal, chunkRows).writer;
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Runs a callback with a writer and returns the final file totals. A successful
 * callback closes the writer. If the callback throws, the helper aborts any open
 * writer and propagates the original error. Aborting cannot undo bytes already
 * written.
 *
 * @example
 * ```ts
 * import { p } from "@par1/par1/writer";
 *
 * const events = p.schema({ id: p.int64(), score: p.int32() });
 * const path = "events.parquet";
 * const result = await p.withParquetWriter(path, events, async (writer) => {
 *   await writer.writeRows([{ id: 1, score: 85 }]);
 *   await writer.writeColumns({
 *     id: new BigInt64Array([2n, 3n]),
 *     score: new Int32Array([90, 95]),
 *   });
 * });
 * console.log(result.numRows); // 3
 * ```
 */
export async function withParquetWriter<S extends Schema>(
  output: ParquetOutput,
  schema: S,
  fn: (writer: ParquetWriter<S>) => Promise<void> | void,
): Promise<WriteResult>;
/**
 * Applies the supplied options before running the callback. The helper closes on
 * success and aborts an open writer on failure. Explicitly aborting inside the
 * callback prevents a successful close.
 */
export async function withParquetWriter<S extends Schema>(
  output: ParquetOutput,
  schema: S,
  options: WriteOptions<ColumnsOf<S>> | undefined,
  fn: (writer: ParquetWriter<S>) => Promise<void> | void,
): Promise<WriteResult>;
export async function withParquetWriter<S extends Schema>(
  output: ParquetOutput,
  schema: S,
  optionsOrFn:
    | WriteOptions<ColumnsOf<S>>
    | ((writer: ParquetWriter<S>) => Promise<void> | void)
    | undefined,
  maybeFn?: (writer: ParquetWriter<S>) => Promise<void> | void,
): Promise<WriteResult> {
  const fn = typeof optionsOrFn === "function" ? optionsOrFn : maybeFn;
  const options = typeof optionsOrFn === "function" ? undefined : optionsOrFn;
  if (typeof fn !== "function") {
    throw new ParquetError("invalid-input", "withParquetWriter requires a callback function");
  }

  const writer = await createParquetWriter(output, schema, options);
  try {
    await fn(writer);
    return await writer.close();
  } catch (err) {
    try {
      await writer.abort(err);
    } catch {
      // Preserve primary failure.
    }
    throw err;
  }
}

/**
 * Writes one complete file and returns its row, group and byte counts. Input can be
 * a column map, a batch, or an iterable of rows and batches. Async iterables such as
 * a reader scan can stream directly into the writer.
 *
 * A local path is created or truncated when the writer opens it.
 */
export async function writeParquet<S extends Schema>(
  output: ParquetOutput,
  schema: S,
  data: WriteDataInput<S>,
  options?: WriteOptions<ColumnsOf<S>>,
): Promise<WriteResult> {
  try {
    const snapped = snapshotOptionKeys<WriteOptions<ColumnsOf<S>>>(
      options,
      WRITE_OPTION_KEYS,
      "writeParquet()",
    );
    return await withParquetWriter(output, schema, snapped, (writer) =>
      feedWriteData(writer, data, snapped?.signal),
    );
  } catch (err) {
    throw toParquetError(err);
  }
}

/**
 * Encodes a complete file into a `Uint8Array`. The input can arrive asynchronously,
 * but the entire encoded file stays in memory. {@link writeParquet} can stream the
 * output instead.
 */
export async function writeParquetToBuffer<S extends Schema>(
  schema: S,
  data: WriteDataInput<S>,
  options?: BufferWriteOptions<ColumnsOf<S>>,
): Promise<ReturnType<Uint8Array["slice"]>> {
  const addon = requireWriterAddon();
  const parsed = snapshotAndSerializeWriteOptions(
    options as BufferWriteOptions<string> | undefined,
    BUFFER_WRITE_OPTION_KEYS,
    "writeParquetToBuffer()",
  );
  const signal = parsed.signal;
  throwIfAborted(signal);

  const serialized = parsed.serialized;
  const chunkRows = resolveColumnChunkRows(parsed.maxRowGroupRows);
  let handle: NativeParquetWriterHandle | undefined;
  let wrapped: WrappedWriter<S> | undefined;

  try {
    const frozenSchema = snapshotSchema(schema);
    handle = addon.createBufferWriter(frozenSchema, serialized);
    wrapped = wrapWriterInternal(handle, frozenSchema, undefined, signal, chunkRows);

    await feedWriteData(wrapped.writer, data, signal);
    return await wrapped.finishBuffer();
  } catch (err) {
    if (wrapped !== undefined) {
      await wrapped.writer.abort(err).catch(() => {});
    } else {
      handle?.abort();
    }

    throw toParquetError(err);
  }
}

/**
 * Encodes a complete file on the calling thread and returns its bytes, including the
 * footer. Accepts a column map, a batch or a synchronous iterable of rows and
 * batches.
 */
export function writeParquetToBufferSync<S extends Schema>(
  schema: S,
  data: SyncWriteDataInput<S>,
  options?: SyncWriteOptions<ColumnsOf<S>>,
): ReturnType<Uint8Array["slice"]> {
  const addon = requireWriterAddon();
  const parsed = snapshotAndSerializeWriteOptions(
    options as SyncWriteOptions<string> | undefined,
    SYNC_WRITE_OPTION_KEYS,
    "writeParquetToBufferSync()",
  );
  const serialized = parsed.serialized;
  let handle: NativeParquetWriterHandle | undefined;

  try {
    const frozenSchema = snapshotSchema(schema);
    handle = addon.createBufferWriter(frozenSchema, serialized);
    const chunkRows = resolveColumnChunkRows(parsed.maxRowGroupRows);

    for (const packed of iterPackedSyncData(frozenSchema, data, chunkRows)) {
      handle.writeColumnsSync(packed.numRows, packed.columns);
    }

    const out = handle.finishSync();
    if (out.buffer === null) {
      throw new ParquetError("general", "Buffer writer did not return an output ArrayBuffer");
    }

    return new Uint8Array(out.buffer);
  } catch (err) {
    handle?.abort();
    throw toParquetError(err);
  }
}
