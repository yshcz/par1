import { fileURLToPath } from "node:url";
import { ParquetError } from "@par1/core";
import { MATERIALIZE_OPTION_KEYS } from "@par1/core/internal";
import { compileFilterInput } from "./filter.js";
import { createAsyncBufferSource, createHttpSource } from "./source.js";
import type {
  AsyncReadSource,
  IoHints,
  OpenOptions,
  ParquetInput,
  ScanOptions,
  SyncOpenOptions,
  SyncScanOptions,
} from "./types.js";

const SYNC_OPEN_KEY_RECORD = {
  footerMode: true,
  footerSizeHint: true,
  pageIndex: true,
  utf8Mode: true,
  binaryAsString: true,
  forceViewTypes: true,
  int96TimeUnit: true,
  int96Timezone: true,
  fieldMatching: true,
  ioHints: true,
  schemaHint: true,
  requestedSchema: true,
} satisfies Record<keyof SyncOpenOptions, true>;

const OPEN_KEY_RECORD = {
  ...SYNC_OPEN_KEY_RECORD,
  signal: true,
} satisfies Record<keyof OpenOptions, true>;

const SYNC_SCAN_KEY_RECORD = {
  columns: true,
  virtualColumns: true,
  filter: true,
  rows: true,
  limit: true,
  offset: true,
  batchSize: true,
  batchBytes: true,
  windowBytes: true,
  fetchPolicy: true,
  prefetchBytes: true,
  ioHints: true,
  verifyChecksums: true,
  pruning: true,
} satisfies Record<keyof SyncScanOptions, true>;

const SCAN_KEY_RECORD = {
  ...SYNC_SCAN_KEY_RECORD,
  signal: true,
} satisfies Record<keyof ScanOptions, true>;

export const SYNC_OPEN_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(SYNC_OPEN_KEY_RECORD),
);
export const OPEN_OPTION_KEYS: ReadonlySet<string> = new Set(Object.keys(OPEN_KEY_RECORD));
export const SYNC_SCAN_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys(SYNC_SCAN_KEY_RECORD),
);
export const SCAN_OPTION_KEYS: ReadonlySet<string> = new Set(Object.keys(SCAN_KEY_RECORD));
export const READ_PARQUET_OPTION_KEYS: ReadonlySet<string> = new Set([
  ...OPEN_OPTION_KEYS,
  ...SCAN_OPTION_KEYS,
]);
export const READ_PARQUET_ROWS_OPTION_KEYS: ReadonlySet<string> = new Set([
  ...READ_PARQUET_OPTION_KEYS,
  ...MATERIALIZE_OPTION_KEYS,
]);

const DEFAULT_REMOTE_SUFFIX_BYTES = 512 * 1024;
const DEFAULT_LOCAL_SUFFIX_BYTES = 64 * 1024;

export function resolveSuffixPrefetchBytes(
  options?: OpenOptions,
  sourceHints?: IoHints,
): number {
  const hint = options?.footerSizeHint;
  if (hint !== undefined && Number.isFinite(hint) && hint > 0) {
    return hint;
  }

  const hints = options?.ioHints ?? sourceHints;
  if (typeof hints === "object" && hints !== null) {
    const prefetch = hints.footerPrefetchBytes;
    if (prefetch !== undefined && Number.isFinite(prefetch) && prefetch > 0) {
      return prefetch;
    }

    if (hints.preset === "local" || hints.preset === "in-memory") {
      return DEFAULT_LOCAL_SUFFIX_BYTES;
    }
  }

  if (hints === "local" || hints === "in-memory") {
    return DEFAULT_LOCAL_SUFFIX_BYTES;
  }

  return DEFAULT_REMOTE_SUFFIX_BYTES;
}

export function serializeOpenOptions(
  options?: OpenOptions | SyncOpenOptions,
  sourceHints?: IoHints,
): Record<string, unknown> | null {
  if (!options && !sourceHints) {
    return null;
  }

  const out: Record<string, unknown> = {};
  if (options?.footerMode !== undefined) out["footerMode"] = options.footerMode;
  if (options?.footerSizeHint !== undefined) out["footerSizeHint"] = options.footerSizeHint;
  if (options?.pageIndex !== undefined) out["pageIndex"] = options.pageIndex;
  if (options?.utf8Mode !== undefined) out["utf8Mode"] = options.utf8Mode;
  if (options?.binaryAsString !== undefined) out["binaryAsString"] = options.binaryAsString;
  if (options?.forceViewTypes !== undefined) out["forceViewTypes"] = options.forceViewTypes;
  if (options?.int96TimeUnit !== undefined) out["int96TimeUnit"] = options.int96TimeUnit;
  if (options?.int96Timezone !== undefined) out["int96Timezone"] = options.int96Timezone;
  if (options?.fieldMatching !== undefined) out["fieldMatching"] = options.fieldMatching;
  if (options?.schemaHint !== undefined) out["schemaHint"] = options.schemaHint;
  if (options?.requestedSchema !== undefined) out["requestedSchema"] = options.requestedSchema;

  const effectiveHints = options?.ioHints ?? sourceHints;
  if (effectiveHints !== undefined) out["ioHints"] = effectiveHints;

  return out;
}

export function serializeScanOptions(
  options?: ScanOptions | SyncScanOptions,
  sourceHints?: IoHints,
): Record<string, unknown> | null {
  if (!options && !sourceHints) {
    return null;
  }

  const out: Record<string, unknown> = {};
  if (options?.columns !== undefined) out["columns"] = [...options.columns];
  if (options?.virtualColumns !== undefined) out["virtualColumns"] = options.virtualColumns;
  if (options?.filter !== undefined) out["filter"] = compileFilterInput(options.filter);
  if (options?.rows !== undefined) out["rows"] = options.rows;
  if (options?.limit !== undefined) out["limit"] = options.limit;
  if (options?.offset !== undefined) out["offset"] = options.offset;
  if (options?.batchSize !== undefined) out["batchSize"] = options.batchSize;
  if (options?.batchBytes !== undefined) out["batchBytes"] = options.batchBytes;
  if (options?.windowBytes !== undefined) out["windowBytes"] = options.windowBytes;
  if (options?.fetchPolicy !== undefined) out["fetchPolicy"] = options.fetchPolicy;
  if (options?.prefetchBytes !== undefined) out["prefetchBytes"] = options.prefetchBytes;
  if (options?.verifyChecksums !== undefined) out["verifyChecksums"] = options.verifyChecksums;
  if (options?.pruning !== undefined) out["pruning"] = options.pruning;

  const effectiveHints = options?.ioHints ?? sourceHints;
  if (effectiveHints !== undefined) out["ioHints"] = effectiveHints;

  return out;
}

export type NormalizedInput =
  | { readonly kind: "path"; readonly path: string }
  | { readonly kind: "buffer"; readonly data: Uint8Array }
  | { readonly kind: "remote"; readonly source: AsyncReadSource };

export function normalizeInput(input: ParquetInput): NormalizedInput {
  if (typeof input === "string") {
    return { kind: "path", path: input };
  }

  if (input instanceof URL) {
    if (input.protocol === "file:") {
      return { kind: "path", path: fileURLToPath(input) };
    }
    if (input.protocol === "http:" || input.protocol === "https:") {
      return { kind: "remote", source: createHttpSource(input) };
    }

    throw new ParquetError(
      "invalid-input",
      `Unsupported URL protocol ${JSON.stringify(input.protocol)} (expected file:, http:, or https:)`,
    );
  }

  if (input instanceof Uint8Array) {
    return { kind: "buffer", data: input };
  }

  if (typeof input === "object" && input !== null) {
    if ("readAt" in input && typeof input.readAt === "function") {
      return { kind: "remote", source: input };
    }

    if (
      "size" in input &&
      typeof input.size === "number" &&
      "slice" in input &&
      typeof input.slice === "function" &&
      "arrayBuffer" in input &&
      typeof input.arrayBuffer === "function"
    ) {
      return { kind: "remote", source: createAsyncBufferSource(input) };
    }
  }

  throw new ParquetError(
    "invalid-input",
    "Expected a file path, URL, Uint8Array, Blob, or AsyncReadSource",
  );
}
