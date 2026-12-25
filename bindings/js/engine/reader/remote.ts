import { ParquetError, isParquetError, type SuffixReadResult } from "@par1/core";
import { abortError, raceWithAbort, throwIfAborted, toParquetError } from "@par1/core/internal";
import { requireReaderAddon } from "#native-reader";
import type {
  NativeFetch,
  NativeMetadataDriverHandle,
  NativeParquetFileHandle,
  NativeScanDriverHandle,
} from "../native/reader-types.js";
import { resolveSuffixPrefetchBytes, serializeOpenOptions } from "./options.js";
import type { AsyncReadSource, OpenOptions } from "./types.js";

const MAX_PRIOR_STEP_FETCH_ERRORS = 256;

export function normalizeReadError(err: unknown): ParquetError {
  const mapped = toParquetError(err);
  if (mapped.code === "general" && !isParquetError(err)) {
    return new ParquetError("io", mapped.message, { cause: err });
  }
  return mapped;
}

export interface FetchErrorTracker {
  record(id: number, error: ParquetError): void;
  advanceStep(): void;
  take(id: number): ParquetError;
  clear(): void;
}

export function createFetchErrorTracker(): FetchErrorTracker {
  // Failures from the active driver step are never evicted, so high-concurrency
  // bursts (even > 64 simultaneous fetches) always preserve exact codes/causes.
  const currentStep = new Map<number, ParquetError>();
  const priorSteps = new Map<number, ParquetError>();

  return {
    record(id: number, error: ParquetError): void {
      currentStep.set(id, error);
    },

    advanceStep(): void {
      if (currentStep.size === 0) return;

      for (const [id, err] of currentStep) {
        if (priorSteps.size >= MAX_PRIOR_STEP_FETCH_ERRORS) {
          const oldest = priorSteps.keys().next().value;
          if (oldest !== undefined) {
            priorSteps.delete(oldest);
          }
        }

        priorSteps.set(id, err);
      }

      currentStep.clear();
    },

    take(id: number): ParquetError {
      const err = currentStep.get(id) ?? priorSteps.get(id);
      currentStep.delete(id);
      priorSteps.delete(id);
      return err ?? new ParquetError("io", `Remote fetch ${id} failed`);
    },

    clear(): void {
      currentStep.clear();
      priorSteps.clear();
    },
  };
}

// One driver step can request several ranges. Reads run concurrently and
// each result goes back to the driver by ID, including EOF and read errors.
// Cancellation (either via caller signal or source abort) ends the entire step.
export async function settleFetches(
  driver: NativeMetadataDriverHandle | NativeScanDriverHandle,
  fetches: readonly NativeFetch[],
  source: AsyncReadSource,
  errors: FetchErrorTracker,
  signal?: AbortSignal,
): Promise<void> {
  const results = await raceWithAbort(
    Promise.all(
      fetches.map(async (f) => {
        try {
          const bytes = await source.readAt(f.offset, f.length, signal);
          return { id: f.id, ok: true as const, bytes };
        } catch (err) {
          if (signal?.aborted) {
            throw abortError(signal);
          }

          const normalized = normalizeReadError(err);
          if (normalized.code === "aborted") {
            throw normalized;
          }

          return {
            id: f.id,
            ok: false as const,
            error: normalized,
          };
        }
      }),
    ),
    signal,
  );

  throwIfAborted(signal);

  for (const res of results) {
    if (res.ok) {
      driver.completeFetch(res.id, res.bytes);
    } else {
      errors.record(res.id, res.error);
      driver.failFetch(res.id, res.error.message, res.error.code === "eof");
    }
  }
}

export async function openRemoteSource(
  source: AsyncReadSource,
  options?: OpenOptions,
): Promise<NativeParquetFileHandle> {
  const addon = requireReaderAddon();
  const signal = options?.signal;
  throwIfAborted(signal);

  const serialized = serializeOpenOptions(options, source.hints);

  let driver: NativeMetadataDriverHandle;
  if (typeof source.readSuffix === "function") {
    const tailLen = resolveSuffixPrefetchBytes(options, source.hints);
    let suffix: SuffixReadResult;
    try {
      suffix = await raceWithAbort(source.readSuffix(tailLen, signal), signal);
    } catch (err) {
      if (signal?.aborted) {
        throw abortError(signal);
      }
      throw normalizeReadError(err);
    }

    driver = addon.createMetadataDriverFromSuffix(suffix.fileSize, suffix.data, serialized);
  } else if (source.byteLength !== undefined) {
    driver = addon.createMetadataDriver(source.byteLength, serialized);
  } else {
    throw new ParquetError(
      "invalid-input",
      "AsyncReadSource must provide either byteLength or readSuffix()",
    );
  }

  const fetchErrors = createFetchErrorTracker();
  try {
    while (true) {
      throwIfAborted(signal);
      const step = await raceWithAbort(driver.stepAsync(), signal);

      if (step.kind === "fetchFailed") {
        throw fetchErrors.take(step.fetchId);
      }
      fetchErrors.advanceStep();

      if (step.kind === "ready") {
        fetchErrors.clear();
        return step.file;
      }

      await settleFetches(driver, step.fetches, source, fetchErrors, signal);
    }
  } catch (err) {
    fetchErrors.clear();
    driver.close();
    throw toParquetError(err);
  }
}
