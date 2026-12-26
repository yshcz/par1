import {
  ParquetError,
  type ColumnBatch,
  type InferWriteRow,
  type Schema,
} from "@par1/core";
import {
  UNBRANDED_BATCH_MSG,
  isColumnBatchLike,
  isUnbrandedBatchLike,
  raceWithAbort,
  throwIfAborted,
} from "@par1/core/internal";
import { DEFAULT_ROW_BATCH_SIZE } from "./options.js";
import {
  type PackedColumns,
  inspectColumnsBatchLength,
  packColumnBatch,
  packColumnsMap,
  packColumnsMapSlice,
  packRowsRange,
} from "./pack/index.js";
import type {
  ColumnsInput,
  ParquetWriter,
  SyncWriteDataInput,
  WriteDataInput,
} from "./types.js";

function isAsyncIterable(value: unknown): value is AsyncIterable<unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { [Symbol.asyncIterator]?: unknown })[Symbol.asyncIterator] === "function"
  );
}

function isSyncIterable(value: unknown): value is Iterable<unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function"
  );
}

function tryColumnBatch(value: unknown, allowIterable: boolean): ColumnBatch | null {
  if (isColumnBatchLike(value)) {
    return value;
  }
  if (
    isUnbrandedBatchLike(value) &&
    (!allowIterable || (!isAsyncIterable(value) && !isSyncIterable(value)))
  ) {
    throw new ParquetError("invalid-input", UNBRANDED_BATCH_MSG);
  }

  return null;
}

export function* iterPackedColumnChunks(
  schema: Schema,
  columns: Readonly<Record<string, unknown>>,
  chunkRows: number,
): Generator<PackedColumns> {
  const totalRows = inspectColumnsBatchLength(schema, columns);
  if (totalRows !== null && totalRows > chunkRows) {
    for (let off = 0; off < totalRows; off += chunkRows) {
      yield packColumnsMapSlice(schema, columns, off, Math.min(totalRows, off + chunkRows));
    }
    return;
  }

  yield packColumnsMap(schema, columns);
}

export function* iterPackedRowSlice(
  schema: Schema,
  rows: readonly Record<string, unknown>[],
  start: number,
  end: number,
  rowBase: number = start,
): Generator<PackedColumns> {
  for (let off = start; off < end; off += DEFAULT_ROW_BATCH_SIZE) {
    yield packRowsRange(
      schema,
      rows,
      off,
      Math.min(end, off + DEFAULT_ROW_BATCH_SIZE),
      rowBase + (off - start),
    );
  }
}

export function* iterPackedRowChunks(
  schema: Schema,
  rows: Iterable<Record<string, unknown>>,
): Generator<PackedColumns> {
  if (isColumnBatchLike(rows)) {
    throw new ParquetError(
      "invalid-input",
      "Expected an Iterable of row objects in writeRows(), got a ColumnBatch; use writeBatch() instead",
    );
  }

  if (isUnbrandedBatchLike(rows) && !isSyncIterable(rows)) {
    throw new ParquetError("invalid-input", UNBRANDED_BATCH_MSG);
  }
  if (!isSyncIterable(rows)) {
    throw new ParquetError("invalid-input", "writeRows() requires a synchronous Iterable of row objects");
  }

  if (Array.isArray(rows)) {
    yield* iterPackedRowSlice(schema, rows, 0, rows.length, 0);
    return;
  }

  let chunk: Record<string, unknown>[] = [];
  let rowOffset = 0;

  for (const row of rows) {
    chunk.push(row);
    if (chunk.length >= DEFAULT_ROW_BATCH_SIZE) {
      const batch = chunk;
      chunk = [];
      yield packRowsRange(schema, batch, 0, batch.length, rowOffset);
      rowOffset += batch.length;
    }
  }

  if (chunk.length > 0) {
    yield packRowsRange(schema, chunk, 0, chunk.length, rowOffset);
  }
}

type SyncDataSegment =
  | { readonly kind: "batch"; readonly batch: ColumnBatch }
  | {
      readonly kind: "rows";
      readonly rows: readonly Record<string, unknown>[];
      readonly start: number;
      readonly end: number;
      readonly rowBase: number;
    }
  | { readonly kind: "columns"; readonly columns: Readonly<Record<string, unknown>> };

function* iterSyncSegments(data: unknown, signal?: AbortSignal): Generator<SyncDataSegment> {
  throwIfAborted(signal);
  const directBatch = tryColumnBatch(data, true);
  if (directBatch !== null) {
    yield { kind: "batch", batch: directBatch };
    return;
  }

  if (isSyncIterable(data)) {
    if (Array.isArray(data)) {
      let runStart = 0;

      for (let i = 0; i < data.length; i += 1) {
        const batch = tryColumnBatch(data[i], false);
        if (batch !== null) {
          if (i > runStart) {
            throwIfAborted(signal);
            yield {
              kind: "rows",
              rows: data as readonly Record<string, unknown>[],
              start: runStart,
              end: i,
              rowBase: runStart,
            };
          }

          throwIfAborted(signal);
          yield { kind: "batch", batch };
          runStart = i + 1;
        }
      }

      if (runStart < data.length) {
        throwIfAborted(signal);
        yield {
          kind: "rows",
          rows: data as readonly Record<string, unknown>[],
          start: runStart,
          end: data.length,
          rowBase: runStart,
        };
      }

      return;
    }

    let rowBuf: Record<string, unknown>[] = [];
    let rowOffset = 0;

    for (const item of data) {
      throwIfAborted(signal);
      const batch = tryColumnBatch(item, false);
      if (batch !== null) {
        if (rowBuf.length > 0) {
          const flush = rowBuf;
          rowBuf = [];
          const base = rowOffset;
          rowOffset += flush.length;
          throwIfAborted(signal);
          yield { kind: "rows", rows: flush, start: 0, end: flush.length, rowBase: base };
        }

        throwIfAborted(signal);
        yield { kind: "batch", batch };
      } else {
        rowBuf.push(item as Record<string, unknown>);
        if (rowBuf.length >= DEFAULT_ROW_BATCH_SIZE) {
          const flush = rowBuf;
          rowBuf = [];
          const base = rowOffset;
          rowOffset += flush.length;
          throwIfAborted(signal);
          yield { kind: "rows", rows: flush, start: 0, end: flush.length, rowBase: base };
        }
      }
    }

    if (rowBuf.length > 0) {
      throwIfAborted(signal);
      yield { kind: "rows", rows: rowBuf, start: 0, end: rowBuf.length, rowBase: rowOffset };
    }

    return;
  }

  yield { kind: "columns", columns: data as Readonly<Record<string, unknown>> };
}

export function* iterPackedSyncData<S extends Schema>(
  schema: S,
  data: SyncWriteDataInput<S>,
  chunkRows: number,
): Generator<PackedColumns> {
  for (const seg of iterSyncSegments(data)) {
    if (seg.kind === "batch") {
      yield packColumnBatch(schema, seg.batch);
    } else if (seg.kind === "rows") {
      yield* iterPackedRowSlice(schema, seg.rows, seg.start, seg.end, seg.rowBase);
    } else {
      yield* iterPackedColumnChunks(schema, seg.columns, chunkRows);
    }
  }
}

export async function feedWriteData<S extends Schema>(
  writer: ParquetWriter<S>,
  data: WriteDataInput<S>,
  signal?: AbortSignal,
): Promise<void> {
  throwIfAborted(signal);
  const directBatch = tryColumnBatch(data, true);
  if (directBatch !== null) {
    await writer.writeBatch(directBatch);
    return;
  }

  if (isAsyncIterable(data)) {
    const iterator = data[Symbol.asyncIterator]();
    let rowBuf: Record<string, unknown>[] = [];
    let exhausted = false;
    let awaitingNext = false;

    const flushRowBuf = async (): Promise<void> => {
      if (rowBuf.length > 0) {
        const batchRows = rowBuf;
        rowBuf = [];
        await writer.writeRows(batchRows as Iterable<InferWriteRow<S>>);
      }
    };

    try {
      while (true) {
        throwIfAborted(signal);
        awaitingNext = true;
        const step = await raceWithAbort(iterator.next(), signal);
        awaitingNext = false;

        if (step.done) {
          exhausted = true;
          break;
        }

        const item = step.value;
        const batch = tryColumnBatch(item, false);
        if (batch !== null) {
          await flushRowBuf();
          await writer.writeBatch(batch);
        } else {
          rowBuf.push(item as Record<string, unknown>);
          if (rowBuf.length >= DEFAULT_ROW_BATCH_SIZE) {
            await flushRowBuf();
          }
        }
      }

      throwIfAborted(signal);
      await flushRowBuf();
    } finally {
      // Follow ECMAScript AsyncIteratorClose: skip return() when iterator.next()
      // itself threw/rejected (unless AbortSignal cancelled while awaiting next).
      if (!exhausted && (signal?.aborted || !awaitingNext) && typeof iterator.return === "function") {
        if (signal?.aborted) {
          // Best-effort producer cleanup without blocking writer abort /
          // WritableStream lock release if the producer is suspended.
          try {
            void Promise.resolve(iterator.return()).catch(() => {});
          } catch {
            // Ignore synchronous iterator.return() errors while aborted.
          }
        } else {
          try {
            await raceWithAbort(iterator.return(), signal);
          } catch {
            // Preserve the primary error that triggered early exit.
          }
        }
      }
    }

    return;
  }

  for (const seg of iterSyncSegments(data, signal)) {
    if (seg.kind === "batch") {
      await writer.writeBatch(seg.batch);
    } else if (seg.kind === "rows") {
      const slice =
        seg.start === 0 && seg.end === seg.rows.length
          ? seg.rows
          : seg.rows.slice(seg.start, seg.end);
      await writer.writeRows(slice as Iterable<InferWriteRow<S>>);
    } else {
      await writer.writeColumns(seg.columns as ColumnsInput<S>);
    }
  }
}
