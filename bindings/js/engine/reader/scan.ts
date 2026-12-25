import type { ColumnBatch } from "@par1/core";
import { freezeSchema, raceWithAbort, throwIfAborted, toParquetError } from "@par1/core/internal";
import { buildColumnBatch } from "../data/batch.js";
import type {
  NativeLocalScanHandle,
  NativeScanDriverHandle,
  NativeSyncScanHandle,
} from "../native/reader-types.js";
import { createFetchErrorTracker, settleFetches } from "./remote.js";
import type { AsyncReadSource, ParquetScan, ScanMetrics, SyncParquetScan } from "./types.js";

function makeAsyncScan(
  nextInternal: () => Promise<ColumnBatch | null>,
  metrics: () => ScanMetrics,
  close: () => Promise<void>,
): ParquetScan {
  // Serialize overlapping nextBatch() calls so concurrent callers cannot race
  // the remote Sans-IO scheduler into an empty NeedFetches spin loop.
  let queue: Promise<unknown> = Promise.resolve();

  function nextBatch(): Promise<ColumnBatch | null> {
    const run = queue.then(() => nextInternal());
    queue = run.catch(() => {});
    return run;
  }

  const scan: ParquetScan = {
    nextBatch,
    metrics,
    close,

    async *[Symbol.asyncIterator](): AsyncIterator<ColumnBatch> {
      try {
        while (true) {
          const batch = await nextBatch();
          if (batch === null) break;
          yield batch;
        }
      } finally {
        await close();
      }
    },

    toReadableStream(): ReadableStream<ColumnBatch> {
      let cancelled = false;

      return new ReadableStream<ColumnBatch>({
        async pull(controller) {
          try {
            const batch = await nextBatch();
            if (cancelled) {
              return;
            }
            if (batch === null) {
              await close();
              if (!cancelled) {
                controller.close();
              }
            } else {
              controller.enqueue(batch);
            }
          } catch (err) {
            await close();
            if (!cancelled) {
              controller.error(err);
            }
          }
        },

        async cancel() {
          cancelled = true;
          await close();
        },
      });
    },

    async [Symbol.asyncDispose](): Promise<void> {
      await close();
    },
  };

  return scan;
}

export function wrapLocalScan(handle: NativeLocalScanHandle, signal?: AbortSignal): ParquetScan {
  const scanSchema = freezeSchema(handle.schema());
  let closed = false;

  async function nextInternal(): Promise<ColumnBatch | null> {
    if (closed) return null;

    try {
      throwIfAborted(signal);
      const raw = await raceWithAbort(handle.nextBatchAsync(), signal);
      if (closed || raw === null) {
        closed = true;
        return null;
      }

      return buildColumnBatch(raw, scanSchema);
    } catch (err) {
      closed = true;
      handle.close();
      throw toParquetError(err);
    }
  }

  async function close(): Promise<void> {
    if (!closed) {
      closed = true;
      handle.close();
    }
  }

  return makeAsyncScan(nextInternal, () => handle.metrics(), close);
}

export function wrapRemoteScan(
  driver: NativeScanDriverHandle,
  source: AsyncReadSource,
  signal?: AbortSignal,
): ParquetScan {
  const scanSchema = freezeSchema(driver.schema());
  const fetchErrors = createFetchErrorTracker();
  let closed = false;

  async function nextInternal(): Promise<ColumnBatch | null> {
    if (closed) return null;

    try {
      while (!closed) {
        throwIfAborted(signal);
        const step = await raceWithAbort(driver.stepAsync(), signal);
        if (closed) {
          return null;
        }

        if (step.kind === "fetchFailed") {
          throw fetchErrors.take(step.fetchId);
        }
        fetchErrors.advanceStep();

        if (step.kind === "batch") {
          return buildColumnBatch(step.batch, scanSchema);
        }
        if (step.kind === "finished") {
          closed = true;
          fetchErrors.clear();
          return null;
        }

        if (step.kind === "needFetches") {
          await settleFetches(driver, step.fetches, source, fetchErrors, signal);
        }
      }

      return null;
    } catch (err) {
      closed = true;
      fetchErrors.clear();
      driver.close();
      throw toParquetError(err);
    }
  }

  async function close(): Promise<void> {
    if (!closed) {
      closed = true;
      fetchErrors.clear();
      driver.close();
    }
  }

  return makeAsyncScan(nextInternal, () => driver.metrics(), close);
}

export function wrapSyncScan(handle: NativeSyncScanHandle): SyncParquetScan {
  const scanSchema = freezeSchema(handle.schema());
  let closed = false;

  function nextBatch(): ColumnBatch | null {
    if (closed) return null;

    try {
      const raw = handle.nextBatch();
      if (raw === null) {
        closed = true;
        return null;
      }

      return buildColumnBatch(raw, scanSchema);
    } catch (err) {
      closed = true;
      handle.close();
      throw toParquetError(err);
    }
  }

  function close(): void {
    if (!closed) {
      closed = true;
      handle.close();
    }
  }

  return {
    nextBatch,
    metrics: () => handle.metrics(),
    close,

    *[Symbol.iterator](): Iterator<ColumnBatch> {
      try {
        while (true) {
          const batch = nextBatch();
          if (batch === null) break;
          yield batch;
        }
      } finally {
        close();
      }
    },

    [Symbol.dispose](): void {
      close();
    },
  };
}
