import { fileURLToPath } from "node:url";
import { ParquetError } from "@par1/core";
import { snapshotOptionKeys } from "@par1/core/internal";
import type {
  AsyncWriteSink,
  BloomFilterOptions,
  BufferWriteOptions,
  ColumnWriteOptions,
  ParquetOutput,
  SyncWriteOptions,
  WriteOptions,
} from "./types.js";

const BLOOM_FILTER_KEY_RECORD = {
  fpp: true,
  ndv: true,
} satisfies Record<keyof BloomFilterOptions, true>;

const COLUMN_WRITE_KEY_RECORD = {
  compression: true,
  compressionLevel: true,
  encoding: true,
  dictionary: true,
  dictionaryPageBytes: true,
  dataPageBytes: true,
  dataPageRows: true,
  dataPageVersion: true,
  statistics: true,
  pageHeaderStatistics: true,
  bloomFilter: true,
} satisfies Record<keyof ColumnWriteOptions, true>;

const SYNC_WRITE_KEY_RECORD = {
  ...COLUMN_WRITE_KEY_RECORD,
  maxRowGroupRows: true,
  maxRowGroupBytes: true,
  pageChecksums: true,
  offsetIndex: true,
  bloomFilterForDictionary: true,
  statisticsTruncateLength: true,
  columnIndexTruncateLength: true,
  rowGroupDistinctCounts: true,
  coerceTypes: true,
  createdBy: true,
  keyValueMetadata: true,
  columns: true,
  parallelColumns: true,
} satisfies Record<keyof SyncWriteOptions<string>, true>;

const BUFFER_WRITE_KEY_RECORD = {
  ...SYNC_WRITE_KEY_RECORD,
  signal: true,
} satisfies Record<keyof BufferWriteOptions<string>, true>;

const WRITE_KEY_RECORD = {
  ...BUFFER_WRITE_KEY_RECORD,
  chunkBytes: true,
} satisfies Record<keyof WriteOptions<string>, true>;

const BLOOM_FILTER_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(BLOOM_FILTER_KEY_RECORD),
);
const COLUMN_WRITE_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(COLUMN_WRITE_KEY_RECORD),
);
export const SYNC_WRITE_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(SYNC_WRITE_KEY_RECORD),
);
export const BUFFER_WRITE_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(BUFFER_WRITE_KEY_RECORD),
);
export const WRITE_OPTION_KEYS: ReadonlySet<string> = new Set(Object.keys(WRITE_KEY_RECORD));

export const DEFAULT_ROW_BATCH_SIZE = 65_536;
export const DEFAULT_COLUMN_CHUNK_ROWS = 131_072;
const MIN_COLUMN_CHUNK_ROWS = 16_384;
const MAX_COLUMN_CHUNK_ROWS = 262_144;

export function resolveColumnChunkRows(maxRowGroupRows?: number | null): number {
  if (
    typeof maxRowGroupRows === "number" &&
    Number.isInteger(maxRowGroupRows) &&
    maxRowGroupRows >= MIN_COLUMN_CHUNK_ROWS &&
    maxRowGroupRows <= MAX_COLUMN_CHUNK_ROWS
  ) {
    // Round down to a multiple of 8 so validity bitmaps slice zero-copy.
    return maxRowGroupRows & ~7;
  }

  return DEFAULT_COLUMN_CHUNK_ROWS;
}

function normalizeBloomFilterOption(value: unknown, context: string): unknown {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return snapshotOptionKeys<BloomFilterOptions>(
      value,
      BLOOM_FILTER_OPTION_KEYS,
      `${context} bloomFilter`,
    ) ?? {};
  }
  return value;
}

export interface SnapshottedWriteOptions {
  readonly signal: AbortSignal | undefined;
  readonly maxRowGroupRows: number | null | undefined;
  readonly serialized: Record<string, unknown> | null;
}

export function snapshotAndSerializeWriteOptions(
  options: WriteOptions<string> | BufferWriteOptions<string> | SyncWriteOptions<string> | undefined,
  allowedKeys: ReadonlySet<string>,
  context: string,
): SnapshottedWriteOptions {
  const snapped = snapshotOptionKeys<WriteOptions<string>>(options, allowedKeys, context);
  if (!snapped) {
    return { signal: undefined, maxRowGroupRows: undefined, serialized: null };
  }

  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(snapped)) {
    if (key === "signal" || value === undefined) {
      continue;
    }
    if (key === "bloomFilter") {
      out[key] = normalizeBloomFilterOption(value, context);
    } else if (
      key === "columns" &&
      typeof value === "object" &&
      value !== null &&
      !Array.isArray(value)
    ) {
      const normalizedCols: Record<string, unknown> = Object.create(null) as Record<
        string,
        unknown
      >;
      for (const [colName, colOpts] of Object.entries(value)) {
        if (colOpts !== undefined && colOpts !== null) {
          const colCtx = `${context} columns[${JSON.stringify(colName)}]`;
          const colSnapped = snapshotOptionKeys<ColumnWriteOptions>(
            colOpts,
            COLUMN_WRITE_OPTION_KEYS,
            colCtx,
          );
          if (colSnapped) {
            const colOut: Record<string, unknown> = { ...colSnapped };
            if (colOut["bloomFilter"] !== undefined) {
              colOut["bloomFilter"] = normalizeBloomFilterOption(colOut["bloomFilter"], colCtx);
            }
            normalizedCols[colName] = colOut;
          } else {
            normalizedCols[colName] = {};
          }
        }
      }
      out[key] = normalizedCols;
    } else {
      out[key] = value;
    }
  }

  return {
    signal: snapped.signal,
    maxRowGroupRows: snapped.maxRowGroupRows,
    serialized: out,
  };
}

export type ResolvedOutput =
  | { readonly kind: "path"; readonly path: string }
  | { readonly kind: "sink"; readonly sink: AsyncWriteSink }
  | { readonly kind: "stream"; readonly stream: WritableStream<Uint8Array> };

export function resolveOutput(output: ParquetOutput): ResolvedOutput {
  if (typeof output === "string") {
    return { kind: "path", path: output };
  }

  if (output instanceof URL) {
    if (output.protocol === "file:") {
      return { kind: "path", path: fileURLToPath(output) };
    }

    throw new ParquetError(
      "invalid-input",
      `Unsupported output URL protocol ${JSON.stringify(output.protocol)} (expected file:)`,
    );
  }

  if (typeof output === "object" && output !== null) {
    if (typeof (output as WritableStream<Uint8Array>).getWriter === "function") {
      return { kind: "stream", stream: output as WritableStream<Uint8Array> };
    }
    if (typeof (output as AsyncWriteSink).write === "function") {
      return { kind: "sink", sink: output as AsyncWriteSink };
    }
  }

  throw new ParquetError(
    "invalid-input",
    "Expected a file path, file URL, AsyncWriteSink, or WritableStream<Uint8Array>",
  );
}
