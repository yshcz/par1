import type { DataType, DictKeyType, Schema } from "@par1/core";
import type { WriteMetrics } from "../writer/types.js";
import type { NativeBaseAddon } from "./addon.js";

/** Raw result returned when finalizing a native writer. */
export interface NativeFinishOutput {
  readonly numRows: number;
  readonly numRowGroups: number;
  readonly bytesWritten: number;
  readonly chunks: readonly ArrayBuffer[];
  readonly buffer: ArrayBuffer | null;
}

/** Common fields shared across non-null native write column payloads. */
interface RawWriteColumnBase {
  readonly length: number;
  readonly validity: Uint8Array | null;
}

/** Fixed-width primitive, decimal, UUID, interval, or fixed-size binary write payload. */
export interface RawWriteFixedPayload extends RawWriteColumnBase {
  readonly kind: "fixed";
  readonly data: Uint8Array;
}

/** Fixed-size list write payload with flat child values. */
export interface RawWriteFixedSizeListPayload extends RawWriteColumnBase {
  readonly kind: "fixedSizeList";
  readonly listSize: number;
  readonly values: RawWriteColumnPayload;
}

/** Discriminated union of raw column payloads handed from TypeScript to Rust `shred_js_columns`. */
export type RawWriteColumnPayload =
  | {
      readonly kind: "null";
      readonly length: number;
      readonly validity: null;
    }
  | (RawWriteColumnBase & {
      readonly kind: "boolean";
      readonly values: Uint8Array;
    })
  | RawWriteFixedPayload
  | (RawWriteColumnBase & {
      readonly kind: "bytes32" | "bytes64";
      readonly offsets: Uint8Array;
      readonly data: Uint8Array;
      readonly isUtf8: boolean;
      readonly sourceType?: DataType | undefined;
    })
  | (RawWriteColumnBase & {
      readonly kind: "jsStrings32" | "jsStrings64";
      readonly strings: readonly unknown[];
      readonly start?: number | undefined;
      readonly rowOffset?: number | undefined;
      readonly inferNulls?: boolean | undefined;
    })
  | (RawWriteColumnBase & {
      readonly kind: "dictionary";
      readonly keyType: DictKeyType;
      readonly keys: Uint8Array;
      readonly dictionary: RawWriteColumnPayload;
    })
  | RawWriteFixedSizeListPayload
  | (RawWriteColumnBase & {
      readonly kind: "list32" | "list64";
      readonly offsets: Uint8Array;
      readonly values: RawWriteColumnPayload;
      readonly keys?: undefined;
    })
  | (RawWriteColumnBase & {
      readonly kind: "list32";
      readonly offsets: Uint8Array;
      readonly keys: RawWriteColumnPayload;
      readonly values: RawWriteColumnPayload;
    })
  | (RawWriteColumnBase & {
      readonly kind: "listView32" | "listView64";
      readonly offsets: Uint8Array;
      readonly sizes: Uint8Array;
      readonly values: RawWriteColumnPayload;
    })
  | (RawWriteColumnBase & {
      readonly kind: "struct";
      readonly fields: readonly RawWriteColumnPayload[];
    });

export interface NativeParquetWriterHandle {
  writeColumnsAsync(
    numRows: number,
    columns: readonly RawWriteColumnPayload[],
  ): Promise<ArrayBuffer[]>;
  writeColumnsSync(numRows: number, columns: readonly RawWriteColumnPayload[]): void;
  flushRowGroupAsync(): Promise<ArrayBuffer[]>;
  flushAsync(): Promise<ArrayBuffer[]>;
  appendMetadata(key: string, value: string | null): void;
  isUsable(): boolean;
  metrics(): WriteMetrics;
  finishAsync(): Promise<NativeFinishOutput>;
  finishSync(): NativeFinishOutput;
  abort(): void;
}

/** Writer-specific native N-API entrypoints exposed when the `writer` feature is compiled in. */
export interface NativeWriterMethods {
  createFileWriter(
    path: string,
    schema: Schema,
    options?: Record<string, unknown> | null,
  ): Promise<NativeParquetWriterHandle>;
  createBufferWriter(
    schema: Schema,
    options?: Record<string, unknown> | null,
  ): NativeParquetWriterHandle;
  createChunkedWriter(
    schema: Schema,
    options?: Record<string, unknown> | null,
  ): NativeParquetWriterHandle;
}

/** Narrowed addon surface guaranteed to expose all `writer` native entrypoints. */
export type NativeWriterAddon = NativeBaseAddon & NativeWriterMethods;
