import {
  ParquetError,
  type ColumnBatch,
  type InferWriteRow,
  type Schema,
} from "@par1/core";
import {
  UNBRANDED_BATCH_MSG,
  isColumnBatchLike,
  raceWithAbort,
  throwIfAborted,
  toParquetError,
} from "@par1/core/internal";
import type { NativeFinishOutput, NativeParquetWriterHandle } from "../native/writer-types.js";
import { iterPackedColumnChunks, iterPackedRowChunks } from "./input.js";
import { DEFAULT_COLUMN_CHUNK_ROWS } from "./options.js";
import { type PackedColumns, packColumnBatch, type packColumnsMap } from "./pack/index.js";
import type {
  AsyncWriteSink,
  ColumnsInput,
  ParquetWriter,
  WriteMetrics,
  WriteResult,
} from "./types.js";

async function emitChunks(
  chunks: readonly ArrayBuffer[],
  sink: AsyncWriteSink | undefined,
  ensureActive: () => void,
  signal?: AbortSignal,
): Promise<void> {
  if (sink === undefined || chunks.length === 0) {
    return;
  }

  for (let i = 0; i < chunks.length; i += 1) {
    throwIfAborted(signal);
    ensureActive();
    const bytes = new Uint8Array(chunks[i]!);
    if (bytes.byteLength > 0) {
      await raceWithAbort(sink.write(bytes), signal);
    }
  }
}

export interface WrappedWriter<S extends Schema> {
  readonly writer: ParquetWriter<S>;
  finishBuffer(): Promise<ReturnType<Uint8Array["slice"]>>;
}

export function wrapWriterInternal<S extends Schema>(
  handle: NativeParquetWriterHandle,
  schema: S,
  sink?: AsyncWriteSink,
  signal?: AbortSignal,
  columnChunkRows: number = DEFAULT_COLUMN_CHUNK_ROWS,
): WrappedWriter<S> {
  let state: "open" | "closed" | "aborted" | "failed" = "open";
  let closedResult: WriteResult | undefined;
  let abortPromise: Promise<void> | undefined;
  let sinkAbortPromise: Promise<void> | undefined;
  let queue: Promise<unknown> = Promise.resolve();

  // Internal abort controller lets writer.abort() unblock an in-flight
  // sink.write() immediately instead of deadlocking behind the serial queue.
  const internalAbort = new AbortController();
  const onExternalAbort = (): void => {
    internalAbort.abort(signal?.reason);
  };

  if (signal !== undefined) {
    if (signal.aborted) {
      internalAbort.abort(signal.reason);
    } else {
      signal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const cleanupSignal = (): void => {
    if (signal !== undefined) {
      signal.removeEventListener("abort", onExternalAbort);
    }
  };

  const effectiveSignal = internalAbort.signal;

  const abortSinkOnce = (reason: unknown): Promise<void> => {
    if (sink?.abort === undefined) {
      return Promise.resolve();
    }

    if (sinkAbortPromise === undefined) {
      sinkAbortPromise = Promise.resolve()
        .then(() => sink.abort!(reason))
        .catch((err) => {
          throw toParquetError(err);
        });
    }

    return sinkAbortPromise;
  };

  const enqueue = <T>(fn: () => Promise<T>): Promise<T> => {
    const run = queue.then(fn);
    queue = run.catch(() => {});
    return run;
  };

  const ensureOpen = (): void => {
    if (state !== "open") {
      throw new ParquetError("invalid-input", `ParquetWriter is already ${state}`);
    }
  };

  const failWriter = async (err: unknown): Promise<void> => {
    if (state === "open") {
      state = "failed";
      cleanupSignal();
      handle.abort();

      try {
        await abortSinkOnce(err);
      } catch {
        // Preserve primary failure.
      }
    }
  };

  const ensureNotAbortedInFlight = (): void => {
    if (state === "aborted") {
      throw new ParquetError("aborted", "ParquetWriter was aborted");
    }
    if (state !== "open") {
      throw new ParquetError("invalid-input", `ParquetWriter is already ${state}`);
    }
  };

  const writePacked = async (
    numRows: number,
    columns: ReturnType<typeof packColumnsMap>["columns"],
    poisonOnValidationError: boolean,
  ): Promise<void> => {
    ensureOpen();
    let nativeCommitted = false;

    try {
      throwIfAborted(effectiveSignal);
      const chunks = await raceWithAbort(handle.writeColumnsAsync(numRows, columns), effectiveSignal);
      nativeCommitted = true;

      await emitChunks(chunks, sink, ensureNotAbortedInFlight, effectiveSignal);
    } catch (err) {
      if (nativeCommitted || poisonOnValidationError || effectiveSignal.aborted || !handle.isUsable()) {
        await failWriter(err);
      }
      throw toParquetError(err);
    }
  };

  const writePackedSequence = async (chunks: Iterable<PackedColumns>): Promise<void> => {
    let wroteAny = false;
    try {
      throwIfAborted(effectiveSignal);
      for (const packed of chunks) {
        await writePacked(packed.numRows, packed.columns, wroteAny);
        wroteAny = true;
      }
    } catch (err) {
      if (wroteAny || effectiveSignal.aborted || !handle.isUsable()) {
        await failWriter(err);
      }
      throw toParquetError(err);
    }
  };

  const finishNative = async (): Promise<NativeFinishOutput> => {
    ensureOpen();
    try {
      throwIfAborted(effectiveSignal);
      const out = await raceWithAbort(handle.finishAsync(), effectiveSignal);
      await emitChunks(out.chunks, sink, ensureNotAbortedInFlight, effectiveSignal);

      throwIfAborted(effectiveSignal);
      ensureNotAbortedInFlight();
      if (sink?.close) {
        await raceWithAbort(sink.close(), effectiveSignal);
      }

      throwIfAborted(effectiveSignal);
      ensureNotAbortedInFlight();

      state = "closed";
      cleanupSignal();
      closedResult = {
        numRows: out.numRows,
        numRowGroups: out.numRowGroups,
        bytesWritten: out.bytesWritten,
      };

      return out;
    } catch (err) {
      await failWriter(err);
      throw toParquetError(err);
    }
  };

  const closeInternal = async (): Promise<WriteResult> => {
    if (state === "closed" && closedResult !== undefined) {
      return closedResult;
    }
    if (state !== "open") {
      throw new ParquetError(
        "invalid-input",
        `ParquetWriter cannot be closed because it is already ${state}`,
      );
    }

    await finishNative();
    return closedResult!;
  };

  const writer: ParquetWriter<S> = {
    schema: schema as unknown as ParquetWriter<S>["schema"],

    writeColumns(columns: ColumnsInput<S>): Promise<void> {
      return enqueue(async () => {
        ensureOpen();
        await writePackedSequence(
          iterPackedColumnChunks(schema, columns as Readonly<Record<string, unknown>>, columnChunkRows),
        );
      });
    },

    writeRows(rows: Iterable<InferWriteRow<S>>): Promise<void> {
      return enqueue(async () => {
        ensureOpen();
        await writePackedSequence(
          iterPackedRowChunks(schema, rows as Iterable<Record<string, unknown>>),
        );
      });
    },

    writeBatch(batch: ColumnBatch): Promise<void> {
      return enqueue(async () => {
        ensureOpen();
        try {
          throwIfAborted(effectiveSignal);
          if (!isColumnBatchLike(batch)) {
            throw new ParquetError("invalid-input", UNBRANDED_BATCH_MSG);
          }

          const packed = packColumnBatch(schema, batch);
          await writePacked(packed.numRows, packed.columns, false);
        } catch (err) {
          if (effectiveSignal.aborted || !handle.isUsable()) {
            await failWriter(err);
          }
          throw toParquetError(err);
        }
      });
    },

    flushRowGroup(): Promise<void> {
      return enqueue(async () => {
        ensureOpen();
        try {
          throwIfAborted(effectiveSignal);
          const chunks = await raceWithAbort(handle.flushRowGroupAsync(), effectiveSignal);
          await emitChunks(chunks, sink, ensureNotAbortedInFlight, effectiveSignal);
        } catch (err) {
          await failWriter(err);
          throw toParquetError(err);
        }
      });
    },

    flush(): Promise<void> {
      return enqueue(async () => {
        ensureOpen();
        try {
          throwIfAborted(effectiveSignal);
          const chunks = await raceWithAbort(handle.flushAsync(), effectiveSignal);
          await emitChunks(chunks, sink, ensureNotAbortedInFlight, effectiveSignal);
        } catch (err) {
          await failWriter(err);
          throw toParquetError(err);
        }
      });
    },

    appendMetadata(key: string, value: string | null): void {
      ensureOpen();
      try {
        handle.appendMetadata(key, value);
      } catch (err) {
        throw toParquetError(err);
      }
    },

    metrics(): WriteMetrics {
      return handle.metrics();
    },

    close(): Promise<WriteResult> {
      return enqueue(closeInternal);
    },

    abort(reason?: unknown): Promise<void> {
      if (state === "closed") {
        return Promise.resolve();
      }
      if (state === "failed") {
        return sinkAbortPromise !== undefined
          ? sinkAbortPromise.catch(() => {})
          : Promise.resolve();
      }

      if (abortPromise !== undefined) {
        return abortPromise;
      }

      state = "aborted";
      cleanupSignal();
      handle.abort();
      internalAbort.abort(
        reason !== undefined ? reason : new ParquetError("aborted", "ParquetWriter was aborted"),
      );

      abortPromise = abortSinkOnce(reason);
      return abortPromise;
    },

    async [Symbol.asyncDispose](): Promise<void> {
      if (state === "open") {
        await writer.abort(
          new ParquetError("aborted", "ParquetWriter disposed before calling close()"),
        );
      } else if (abortPromise !== undefined) {
        await abortPromise.catch(() => {});
      } else if (sinkAbortPromise !== undefined) {
        await sinkAbortPromise.catch(() => {});
      }
    },
  };

  return {
    writer,

    finishBuffer(): Promise<ReturnType<Uint8Array["slice"]>> {
      return enqueue(async () => {
        const out = await finishNative();
        if (out.buffer === null) {
          throw new ParquetError("general", "Buffer writer did not return an output ArrayBuffer");
        }

        return new Uint8Array(out.buffer);
      });
    },
  };
}
