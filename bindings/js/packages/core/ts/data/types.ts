import type { TypedSchema } from "../schema/field.js";
import type { InferReadRow } from "../schema/infer.js";
import type { DictKeyType, IntervalUnit, Schema, TimeUnit } from "../schema/types.js";
import type { Float16ArrayLike, MaterializeOptions } from "../types.js";

declare abstract class ColumnBatchBrand {
  // Prototype method with `this: never` (no private/protected) so distinct
  // `@par1/core` patch versions stay structurally compatible, plain objects and
  // spreads are rejected, and calling it is rejected at compile time.
  "~par1Batch"(this: never): "ColumnBatch";
}

/** Logical types stored in fixed-width primitive buffers. */
export type PrimitiveColumnType =
  | "int8"
  | "int16"
  | "int32"
  | "int64"
  | "uint8"
  | "uint16"
  | "uint32"
  | "uint64"
  | "float16"
  | "float32"
  | "float64"
  | "date32"
  | "date64"
  | "time32"
  | "time64"
  | "timestamp"
  | "duration"
  | "interval";

/** Maps each {@link PrimitiveColumnType} tag to its backing TypedArray type. */
interface PrimitiveColumnArrayMap {
  readonly int8: Int8Array;
  readonly int16: Int16Array;
  readonly int32: Int32Array;
  readonly int64: BigInt64Array;
  readonly uint8: Uint8Array;
  readonly uint16: Uint16Array;
  readonly uint32: Uint32Array;
  readonly uint64: BigUint64Array;
  readonly float16: Float16ArrayLike | Uint16Array;
  readonly float32: Float32Array;
  readonly float64: Float64Array;
  readonly date32: Int32Array;
  readonly date64: BigInt64Array;
  readonly time32: Int32Array;
  readonly time64: BigInt64Array;
  readonly timestamp: BigInt64Array;
  readonly duration: BigInt64Array;
  readonly interval: Uint8Array;
}

/** Maps each {@link PrimitiveColumnType} tag to its materialized element value type. */
interface PrimitiveColumnValueMap {
  readonly int8: number | null;
  readonly int16: number | null;
  readonly int32: number | null;
  readonly int64: bigint | number | string | null;
  readonly uint8: number | null;
  readonly uint16: number | null;
  readonly uint32: number | null;
  readonly uint64: bigint | number | string | null;
  readonly float16: number | null;
  readonly float32: number | null;
  readonly float64: number | null;
  readonly date32: number | Date | null;
  readonly date64: bigint | number | Date | null;
  readonly time32: number | null;
  readonly time64: bigint | null;
  readonly timestamp: bigint | number | Date | null;
  readonly duration: bigint | null;
  readonly interval: Uint8Array | null;
}

/**
 * Access to the rows of one column. A view can share memory with its parent batch
 * and other slices. All exposed buffers must be treated as read-only.
 */
export interface ColumnViewBase<TValue = unknown> {
  /** Number of logical rows in this view, including nulls. */
  readonly length: number;
  /** Number of null rows in this view. */
  readonly nullCount: number;
  /**
   * Packed validity bits, least significant bit first. A set bit means valid.
   * If `validity` is `null`, all rows are valid except in a column of kind
   * `"null"`, where all rows are null.
   */
  readonly validity: Uint8Array | null;
  /**
   * Reads a zero-based row. A missing value is `null` and an invalid index returns
   * `undefined`. Negative indices do not count from the end.
   */
  at(index: number, options?: MaterializeOptions): TValue | undefined;
  /**
   * Returns a JavaScript array of all row values, applying the same conversions as
   * `at()`. Nested typed arrays and byte views can still share storage.
   */
  toArray(options?: MaterializeOptions): TValue[];
}

/** A column of nulls with no value buffer or validity bitmap. */
export interface NullColumnView extends ColumnViewBase<null> {
  readonly kind: "null";
  readonly validity: null;
}

/**
 * A primitive column with a known logical type and the corresponding buffer and row
 * value types.
 */
export interface PrimitiveColumnViewOf<K extends PrimitiveColumnType>
  extends ColumnViewBase<PrimitiveColumnValueMap[K]> {
  readonly kind: "primitive";
  /** Logical type that determines the representation of `values`. */
  readonly type: K;
  /**
   * Raw storage before conversions. The validity bitmap determines which entries
   * contain values.
   */
  readonly values: PrimitiveColumnArrayMap[K];
  /** Unit of the underlying time, timestamp, duration or interval values. */
  readonly unit?: K extends "time32"
    ? "second" | "millisecond" | undefined
    : K extends "time64"
      ? "microsecond" | "nanosecond" | undefined
      : K extends "timestamp" | "duration"
        ? TimeUnit | undefined
        : K extends "interval"
          ? IntervalUnit | undefined
          : undefined;
  /** Timestamp time zone, or null for timestamps without a zone. */
  readonly timezone?: K extends "timestamp" ? string | null | undefined : undefined;
}

/**
 * A fixed-width column of numbers, dates, times, durations or intervals. Checking
 * `column.type` narrows `column.values`. An int64 column holds a `BigInt64Array`
 * even when `at()` returns strings.
 */
export type PrimitiveColumnView<TType extends PrimitiveColumnType = PrimitiveColumnType> =
  TType extends PrimitiveColumnType ? PrimitiveColumnViewOf<TType> : never;

/** Bit-packed booleans with a separate validity bitmap. */
export interface BooleanColumnView extends ColumnViewBase<boolean | null> {
  readonly kind: "boolean";
  /**
   * Row `i` uses bit `i % 8` of byte `Math.floor(i / 8)`, counting from the
   * least significant bit.
   */
  readonly values: Uint8Array;
}

/**
 * A string column that decodes UTF-8 on demand. Byte offsets can start above zero in
 * a slice.
 */
export interface Utf8ColumnView extends ColumnViewBase<string | null> {
  readonly kind: "utf8";
  /** Shared UTF-8 bytes. A slice can retain bytes outside the selected rows. */
  readonly data: Uint8Array;
  /** Byte boundaries into `data`. Row `i` ends just before `offsets[i + 1]`. */
  readonly offsets: Int32Array | BigInt64Array;
  /** When true, byte offsets also count UTF-16 code units. */
  readonly isAscii: boolean;
}

/** Variable-length byte sequences. A non-null row is a view into `data`. */
export interface BinaryColumnView extends ColumnViewBase<Uint8Array | null> {
  readonly kind: "binary";
  /** Payload shared by the rows in this column. */
  readonly data: Uint8Array;
  /** Byte boundaries into `data`. A slice can have a nonzero first offset. */
  readonly offsets: Int32Array | BigInt64Array;
}

/** Fixed-width opaque binary or 16-byte UUID column view. */
export type FixedBinaryColumnView =
  | (ColumnViewBase<Uint8Array | null> & {
      readonly kind: "fixedSizeBinary";
      readonly byteWidth: number;
      readonly data: Uint8Array;
    })
  | (ColumnViewBase<string | Uint8Array | null> & {
      readonly kind: "uuid";
      readonly byteWidth: number;
      readonly data: Uint8Array;
    });

/**
 * A column of signed, unscaled integers. A scale of 2 makes the stored integer 1234
 * represent 12.34.
 */
export interface DecimalColumnView
  extends ColumnViewBase<string | number | bigint | Uint8Array | null> {
  readonly kind: "decimal";
  /** Maximum number of significant decimal digits. */
  readonly precision: number;
  /** The stored integer is multiplied by `10 ** -scale` to obtain the decimal value. */
  readonly scale: number;
  /** Bytes per integer, either 4, 8, 16 or 32. */
  readonly byteWidth: number;
  /**
   * Unscaled integers for decimal32 and decimal64, or little-endian signed bytes for
   * decimal128 and decimal256.
   */
  readonly data: Int32Array | BigInt64Array | Uint8Array;
}

/** A dictionary column with a known key type. */
export interface DictColumnViewOf<K extends DictKeyType> extends ColumnViewBase<unknown> {
  readonly kind: "dictionary";
  /** Integer type used to index the dictionary. */
  readonly keyType: K;
  /** Zero-based indices into `dictionary` for valid rows. */
  readonly keys: PrimitiveColumnArrayMap[K];
  /** Shared entries. Several rows can refer to the same entry. */
  readonly dictionary: ColumnView;
}

/**
 * Rows represented by indices into a shared dictionary. Checking `keyType` narrows
 * `keys` to its typed array. `at()` returns the decoded value.
 */
export type DictColumnView<TKey extends DictKeyType = DictKeyType> =
  TKey extends DictKeyType ? DictColumnViewOf<TKey> : never;

/**
 * A column of equal-length lists, such as embedding vectors.
 *
 * For a valid row, `at()` returns a shared typed subarray when child values need no
 * conversion and have no validity bitmap. This includes float32 and float64,
 * integers up to 32 bits and time32. Other children, including int64 and float16,
 * produce ordinary arrays.
 *
 * `toArray()` always returns an outer JavaScript array. Each element has the same
 * representation as the corresponding call to `at()`.
 */
export interface FixedSizeListView extends ColumnViewBase<unknown> {
  readonly kind: "fixedSizeList";
  /** Number of child positions per row, including null rows. */
  readonly listSize: number;
  /** Flat child column. Row `i` starts at `i * listSize`. */
  readonly values: ColumnView;
}

/** Variable-length lists backed by a shared child column. */
export interface ListColumnView extends ColumnViewBase<unknown[] | null> {
  readonly kind: "list";
  /**
   * Starting indices in `values`. Without `sizes`, the next offset is the exclusive
   * end.
   */
  readonly offsets: Int32Array | BigInt64Array;
  /**
   * Element counts for list views. When present, the exclusive end of row
   * `i` is `offsets[i] + sizes[i]`.
   */
  readonly sizes?: Int32Array | BigInt64Array | undefined;
  /** Shared child column. Slicing the parent can retain the full child column. */
  readonly values: ColumnView;
}

/** A column of nested objects. A null struct hides all its children for that row. */
export interface StructColumnView extends ColumnViewBase<Record<string, unknown> | null> {
  readonly kind: "struct";
  /**
   * Child views with their own validity. Dotted lookup through
   * {@link ColumnBatch.column} also accounts for null parents.
   */
  readonly fields: Readonly<Record<string, ColumnView>>;
  /** Child names in schema order. */
  readonly fieldNames: readonly string[];
}

/**
 * Each valid row decodes to a JavaScript `Map` from matching ranges of keys and
 * values.
 */
export interface MapColumnView extends ColumnViewBase<Map<unknown, unknown> | null> {
  readonly kind: "map";
  /** Entry boundaries shared by the key and value columns. */
  readonly offsets: Int32Array | BigInt64Array;
  /** Keys for all entries, in the same order as `values`. */
  readonly keys: ColumnView;
  /** Values for all entries, in the same order as `keys`. */
  readonly values: ColumnView;
}

/**
 * A column returned by {@link ColumnBatch.column}. The `kind` tag identifies the
 * storage layout. All layouts support `at()` and `toArray()`.
 *
 * Buffers may be shared across batches, slices and materialized rows. Mutating or
 * detaching them can invalidate other views. A slice that starts partway through a
 * byte repacks boolean values and validity bits as needed.
 */
export type ColumnView =
  | NullColumnView
  | PrimitiveColumnView
  | BooleanColumnView
  | Utf8ColumnView
  | BinaryColumnView
  | FixedBinaryColumnView
  | DecimalColumnView
  | DictColumnView
  | FixedSizeListView
  | ListColumnView
  | StructColumnView
  | MapColumnView;

/**
 * A group of rows stored by column. Batches remain readable after the scan and file
 * close. A writer can accept a batch directly without converting it to row objects.
 *
 * Slices and views can share backing buffers. Holding a small slice can keep the
 * original allocation alive. Exposed arrays are for read-only access.
 */
export interface ColumnBatch<S extends Schema = Schema> extends ColumnBatchBrand {
  /** Rows in this batch or slice. */
  readonly numRows: number;
  /** Top-level columns in this batch. */
  readonly numColumns: number;
  /** The output schema after projection and any virtual columns. */
  readonly schema: S extends TypedSchema<infer TFields> ? TypedSchema<TFields> : Schema;
  /**
   * Looks up a column by zero-based index or name. Exact top-level names take
   * precedence over dotted struct paths. A path such as `"request.city"` also
   * reflects nulls in the enclosing struct.
   *
   * @throws A ParquetError with code `"invalid-input"` for a missing name or invalid
   * index.
   */
  column(nameOrIndex: string | number): ColumnView;
  /**
   * Returns a frozen lookup of top-level names to views. The views share the batch's
   * buffers.
   */
  columns(): Readonly<Record<string, ColumnView>>;
  /** Yields one row object at a time using the default conversions. */
  rows(): IterableIterator<InferReadRow<S>>;
  /**
   * Yields one row at a time with the requested conversions. Iteration avoids
   * allocating an array of all rows.
   */
  rows<const TOpts extends MaterializeOptions | undefined>(
    options: TOpts,
  ): IterableIterator<InferReadRow<S, TOpts>>;
  /** Builds an array of all rows using the default conversions. */
  toRows(): InferReadRow<S>[];
  /**
   * Builds an array of all rows using the requested conversions. Literal options
   * refine the inferred property types.
   */
  toRows<const TOpts extends MaterializeOptions | undefined>(
    options: TOpts,
  ): InferReadRow<S, TOpts>[];
  /**
   * Returns a window starting at zero-based `offset`. The second argument is a row
   * count and defaults to the remaining rows. Arguments are truncated and clamped to
   * the available range. NaN is invalid.
   *
   * For example, `batch.slice(2, 3)` selects rows 2, 3 and 4 when available.
   */
  slice(offset: number, length?: number): ColumnBatch<S>;
}
