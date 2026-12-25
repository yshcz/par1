import type {
  DictKeyType,
  IntervalUnit,
  PrimitiveColumnType,
  Schema,
  TimeUnit,
} from "@par1/core";
import type { FileMetadata, ScanMetrics } from "../reader/types.js";
import type { NativeBaseAddon } from "./addon.js";

/** Native buffer descriptor referencing either the shared V8 slab (`ext === -1`) or an external `ArrayBuffer`. */
export interface RawBufRef {
  readonly ext: number;
  readonly byteOffset: number;
  readonly byteLength: number;
}

/** Common fields shared across raw columnar payloads returned by Rust `export_batch`. */
interface RawColumnBase {
  readonly length: number;
  readonly nullCount: number;
  readonly validity: RawBufRef | null;
}

/** Canonical fixed-width type tags emitted in `RawColumnPayload` with `kind: "fixed"`. */
type RawFixedTypeTag =
  | PrimitiveColumnType
  | "fixed-size-binary"
  | "uuid"
  | "decimal32"
  | "decimal64"
  | "decimal128"
  | "decimal256";

/** Discriminated union of raw columnar payloads transferred from Rust N-API to TypeScript. */
export type RawColumnPayload =
  | {
      readonly kind: "null";
      readonly length: number;
      readonly nullCount: number;
      readonly validity: null;
    }
  | (RawColumnBase & {
      readonly kind: "boolean";
      readonly values: RawBufRef;
    })
  | (RawColumnBase & {
      readonly kind: "fixed";
      readonly typeTag: RawFixedTypeTag;
      readonly byteWidth: number;
      readonly values: RawBufRef;
      readonly unit?: TimeUnit | IntervalUnit | undefined;
      readonly timezone?: string | null | undefined;
      readonly precision?: number | undefined;
      readonly scale?: number | undefined;
    })
  | (RawColumnBase & {
      readonly kind: "utf8";
      readonly data: RawBufRef;
      readonly offsets: RawBufRef;
      readonly offsetWidth: 4 | 8;
      readonly isAscii: boolean;
    })
  | (RawColumnBase & {
      readonly kind: "binary";
      readonly data: RawBufRef;
      readonly offsets: RawBufRef;
      readonly offsetWidth: 4 | 8;
    })
  | (RawColumnBase & {
      readonly kind: "dictionary";
      readonly keyType: DictKeyType;
      readonly keys: RawBufRef;
      readonly dictionary: RawColumnPayload;
    })
  | (RawColumnBase & {
      readonly kind: "fixedSizeList";
      readonly listSize: number;
      readonly values: RawColumnPayload;
    })
  | (RawColumnBase & {
      readonly kind: "list";
      readonly offsets: RawBufRef;
      readonly offsetWidth: 4 | 8;
      readonly values: RawColumnPayload;
    })
  | (RawColumnBase & {
      readonly kind: "listView";
      readonly offsets: RawBufRef;
      readonly sizes: RawBufRef;
      readonly offsetWidth: 4 | 8;
      readonly values: RawColumnPayload;
    })
  | (RawColumnBase & {
      readonly kind: "struct";
      readonly fieldNames: readonly string[];
      readonly fields: readonly RawColumnPayload[];
    })
  | (RawColumnBase & {
      readonly kind: "map";
      readonly offsets: RawBufRef;
      readonly offsetWidth: 4 | 8;
      readonly keys: RawColumnPayload;
      readonly values: RawColumnPayload;
    });

/**
 * One scan result before the reader builds column views. Each column describes
 * its layout with byte ranges into the shared slab or the external buffers.
 * These buffers keep the data alive independently of the scan handle.
 */
export interface RawBatchPayload {
  readonly numRows: number;
  readonly slab: ArrayBuffer;
  readonly externals: readonly ArrayBuffer[];
  readonly columns: readonly RawColumnPayload[];
}

/** Coalesced storage byte-range fetch requested by a native sans-IO driver. */
export interface NativeFetch {
  readonly id: number;
  readonly offset: number;
  readonly length: number;
  readonly priority: number;
}

type NativeMetadataStep =
  | { readonly kind: "needFetches"; readonly fetches: readonly NativeFetch[] }
  | { readonly kind: "ready"; readonly file: NativeParquetFileHandle }
  | { readonly kind: "fetchFailed"; readonly fetchId: number };

type NativeScanStep =
  | { readonly kind: "needFetches"; readonly fetches: readonly NativeFetch[] }
  | { readonly kind: "batch"; readonly batch: RawBatchPayload }
  | { readonly kind: "finished" }
  | { readonly kind: "fetchFailed"; readonly fetchId: number };

export interface NativeLocalScanHandle {
  schema(): Schema;
  nextBatchAsync(): Promise<RawBatchPayload | null>;
  metrics(): ScanMetrics;
  close(): void;
}

export interface NativeSyncScanHandle {
  schema(): Schema;
  nextBatch(): RawBatchPayload | null;
  metrics(): ScanMetrics;
  close(): void;
}

export interface NativeScanDriverHandle {
  schema(): Schema;
  stepAsync(): Promise<NativeScanStep>;
  completeFetch(id: number, data: Uint8Array): void;
  failFetch(id: number, message: string, isEof: boolean): void;
  metrics(): ScanMetrics;
  close(): void;
}

export interface NativeMetadataDriverHandle {
  stepAsync(): Promise<NativeMetadataStep>;
  completeFetch(id: number, data: Uint8Array): void;
  failFetch(id: number, message: string, isEof: boolean): void;
  close(): void;
}

export interface NativeParquetFileHandle {
  metadata(): FileMetadata;
  rowGroupsInByteRange(start: number, end: number): number[];
  createLocalScan(options?: Record<string, unknown> | null): NativeLocalScanHandle;
  createSyncScan(options?: Record<string, unknown> | null): NativeSyncScanHandle;
  createRemoteScanDriver(options?: Record<string, unknown> | null): NativeScanDriverHandle;
  close(): void;
}

/** Reader-specific native N-API entrypoints exposed when the `reader` feature is compiled in. */
export interface NativeReaderMethods {
  openFilePath(
    path: string,
    options?: Record<string, unknown> | null,
  ): Promise<NativeParquetFileHandle>;
  openFileBuffer(
    data: Uint8Array,
    options?: Record<string, unknown> | null,
  ): Promise<NativeParquetFileHandle>;
  openFileBufferSync(
    data: Uint8Array,
    options?: Record<string, unknown> | null,
  ): NativeParquetFileHandle;
  readMetadataPath(
    path: string,
    options?: Record<string, unknown> | null,
  ): Promise<FileMetadata>;
  readMetadataBufferSync(
    data: Uint8Array,
    options?: Record<string, unknown> | null,
  ): FileMetadata;
  createMetadataDriver(
    fileSize: number,
    options?: Record<string, unknown> | null,
  ): NativeMetadataDriverHandle;
  createMetadataDriverFromSuffix(
    fileSize: number,
    tail: Uint8Array,
    options?: Record<string, unknown> | null,
  ): NativeMetadataDriverHandle;
}

/** Narrowed addon surface guaranteed to expose all `reader` native entrypoints. */
export type NativeReaderAddon = NativeBaseAddon & NativeReaderMethods;
