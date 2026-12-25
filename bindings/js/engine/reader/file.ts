import { ParquetError, type Schema } from "@par1/core";
import { freezeSchema, snapshotOptionKeys, toParquetError } from "@par1/core/internal";
import type { NativeParquetFileHandle } from "../native/reader-types.js";
import {
  SCAN_OPTION_KEYS,
  SYNC_SCAN_OPTION_KEYS,
  serializeScanOptions,
} from "./options.js";
import { wrapLocalScan, wrapRemoteScan, wrapSyncScan } from "./scan.js";
import type {
  AsyncReadSource,
  FileMetadata,
  IoHints,
  ParquetFile,
  ParquetScan,
  ScanOptions,
  SyncParquetFile,
  SyncParquetScan,
  SyncScanOptions,
} from "./types.js";

export function wrapAsyncFile<S extends Schema = Schema>(
  handle: NativeParquetFileHandle,
  remoteSource?: AsyncReadSource,
  openHints?: IoHints,
): ParquetFile<S> {
  const meta = handle.metadata();
  freezeSchema(meta.schema);

  const defaultScanHints = openHints ?? remoteSource?.hints;
  let closed = false;

  const ensureOpen = (): void => {
    if (closed) {
      throw new ParquetError("invalid-input", "ParquetFile is already closed");
    }
  };

  const closeHandle = (): void => {
    if (!closed) {
      closed = true;
      handle.close();
    }
  };

  function scan(
    options?: Omit<ScanOptions, "columns" | "virtualColumns"> & {
      readonly columns?: undefined;
      readonly virtualColumns?: undefined;
    },
  ): ParquetScan<S>;
  function scan(options?: ScanOptions): ParquetScan;
  function scan(options?: ScanOptions): ParquetScan {
    ensureOpen();
    const snapped = snapshotOptionKeys<ScanOptions>(options, SCAN_OPTION_KEYS, "ParquetFile.scan()");
    const serialized = serializeScanOptions(snapped, defaultScanHints);

    try {
      if (remoteSource !== undefined) {
        const driver = handle.createRemoteScanDriver(serialized);
        return wrapRemoteScan(driver, remoteSource, snapped?.signal);
      }

      const localScan = handle.createLocalScan(serialized);
      return wrapLocalScan(localScan, snapped?.signal);
    } catch (err) {
      throw toParquetError(err);
    }
  }

  return {
    ...meta,
    schema: meta.schema as unknown as ParquetFile<S>["schema"],

    metadata(): FileMetadata {
      return meta;
    },

    rowGroupsInByteRange(start: number, end: number): readonly number[] {
      ensureOpen();
      try {
        return handle.rowGroupsInByteRange(start, end);
      } catch (err) {
        throw toParquetError(err);
      }
    },

    scan,
    async close(): Promise<void> {
      closeHandle();
    },

    async [Symbol.asyncDispose](): Promise<void> {
      closeHandle();
    },
  };
}

export function wrapSyncFile<S extends Schema = Schema>(
  handle: NativeParquetFileHandle,
): SyncParquetFile<S> {
  const meta = handle.metadata();
  freezeSchema(meta.schema);
  let closed = false;

  const ensureOpen = (): void => {
    if (closed) {
      throw new ParquetError("invalid-input", "SyncParquetFile is already closed");
    }
  };

  const closeHandle = (): void => {
    if (!closed) {
      closed = true;
      handle.close();
    }
  };

  function scan(
    options?: Omit<SyncScanOptions, "columns" | "virtualColumns"> & {
      readonly columns?: undefined;
      readonly virtualColumns?: undefined;
    },
  ): SyncParquetScan<S>;
  function scan(options?: SyncScanOptions): SyncParquetScan;
  function scan(options?: SyncScanOptions): SyncParquetScan {
    ensureOpen();
    const snapped = snapshotOptionKeys<SyncScanOptions>(
      options,
      SYNC_SCAN_OPTION_KEYS,
      "SyncParquetFile.scan()",
    );
    try {
      const serialized = serializeScanOptions(snapped);
      return wrapSyncScan(handle.createSyncScan(serialized));
    } catch (err) {
      throw toParquetError(err);
    }
  }

  return {
    ...meta,
    schema: meta.schema as unknown as SyncParquetFile<S>["schema"],

    metadata(): FileMetadata {
      return meta;
    },

    rowGroupsInByteRange(start: number, end: number): readonly number[] {
      ensureOpen();
      try {
        return handle.rowGroupsInByteRange(start, end);
      } catch (err) {
        throw toParquetError(err);
      }
    },

    scan,
    close(): void {
      closeHandle();
    },

    [Symbol.dispose](): void {
      closeHandle();
    },
  };
}
