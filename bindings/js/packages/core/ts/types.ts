/** Optional compression codecs that can be compiled into the native addon. */
export type CompiledCodec = "snappy" | "brotli" | "gzip" | "lz4" | "zstd";

/**
 * Capabilities of the loaded native binary. A valid codec name may still require a
 * different build.
 */
export interface CompiledFeatures {
  /** Whether this binary can open and scan Parquet files. */
  readonly reader: boolean;
  /** Whether this binary can encode Parquet files. */
  readonly writer: boolean;
  /** Available compression codecs. Uncompressed data requires no codec. */
  readonly codecs: readonly CompiledCodec[];
}

/** How signed and unsigned 64-bit integers become JavaScript values. */
export type Int64Mode = "bigint" | "number" | "number-lossy" | "string";

/**
 * How timestamps and dates become JavaScript values. Time-of-day and duration
 * columns retain their declared units.
 */
export type TimestampMode = "bigint" | "date" | "number";

/** How decimals are returned, from scaled text to the underlying integer or bytes. */
export type DecimalMode = "string" | "number" | "bigint" | "raw";

/** A decoded JavaScript number or the raw 16-bit floating-point pattern. */
export type Float16Mode = "number" | "uint16";

/** A hyphenated UUID string or its 16 bytes. */
export type UuidMode = "string" | "bytes";

/**
 * Controls how column values become JavaScript values in rows, arrays and calls to
 * `at()`. These options leave the underlying column buffers unchanged.
 *
 * With a typed requested schema, literal options also determine the result of
 * `p.output` and `p.infer`.
 */
export interface MaterializeOptions {
  /**
   * Defaults to `"bigint"`. `"string"` returns decimal text. `"number"` throws an
   * `invalid-input` error outside the safe integer range. `"number-lossy"` allows
   * rounding.
   */
  readonly int64?: Int64Mode | undefined;
  /**
   * The default, `"bigint"`, preserves timestamp counts in the column's unit and
   * date64 milliseconds.
   *
   * `"number"` returns Unix milliseconds for `timestamp` and `date64`, and `"date"`
   * returns a `Date` for `timestamp`, `date64`, and `date32`. Both round
   * submillisecond timestamps down, including before the epoch.
   *
   * `date32` stays a 32-bit day count since 1970-01-01 in both `"bigint"` and
   * `"number"` modes so calendar dates round-trip consistently with writes and
   * filters.
   */
  readonly timestamps?: TimestampMode | undefined;
  /**
   * Defaults to exact decimal text. `"number"` can lose precision. `"bigint"`
   * returns the unscaled integer, so `"12.34"` at scale 2 becomes `1234n`. `"raw"`
   * exposes a byte view of the stored integer.
   */
  readonly decimal?: DecimalMode | undefined;
  /**
   * Defaults to decoded numbers. `"uint16"` returns each raw IEEE 754 bit pattern as
   * a number.
   */
  readonly float16?: Float16Mode | undefined;
  /**
   * Defaults to `"string"`. `"bytes"` returns a 16-byte view that shares column
   * storage.
   */
  readonly uuid?: UuidMode | undefined;
}

/** Minimal ES2025 `Float16Array` structural view for compatibility with ES2023 TypeScript targets. */
export interface Float16ArrayLike extends ArrayBufferView, ArrayLike<number>, Iterable<number> {
  readonly BYTES_PER_ELEMENT: number;
  readonly [Symbol.toStringTag]: "Float16Array";
  subarray(begin?: number, end?: number): Float16ArrayLike;
}

/** TypedArray union exposed on primitive and dictionary-key columns. */
export type NumericTypedArray =
  | Int8Array
  | Int16Array
  | Int32Array
  | BigInt64Array
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | BigUint64Array
  | Float16ArrayLike
  | Float32Array
  | Float64Array;
