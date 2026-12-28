import { ParquetError } from "../errors.js";
import { snapshotOptionKeys } from "../options.js";
import { registerFrozenSchema } from "./freeze.js";
import {
  makeFieldDef,
  toField,
  type AnyFieldDef,
  type FieldDef,
  type GeographyFieldOptions,
  type GeometryFieldOptions,
  type MapFieldOptions,
  type TypedSchema,
} from "./field.js";
import type {
  BinaryLayout,
  DictKeyType,
  EdgeInterpolationAlgorithm,
  Field,
  IntervalUnit,
  TimeUnit,
} from "./types.js";
import type { Float16ArrayLike, NumericTypedArray } from "../types.js";

// Keep read tags as file-local (non-exported) structural type aliases so
// consumer projects with `declaration: true` inline them without TS2742
// references to internal `@par1/core` subpaths.
type ReadInt64Tag = { readonly __par1Read: "int64" };
type ReadDate32Tag = { readonly __par1Read: "date32" };
type ReadTimestampTag = { readonly __par1Read: "timestamp" };
type ReadDecimalTag = { readonly __par1Read: "decimal" };
type ReadUuidTag = { readonly __par1Read: "uuid" };
type ReadListTag<TItem> = { readonly __par1Read: "list"; readonly item: TItem };
type ReadFixedListTag<TItem, TFlatArray> = {
  readonly __par1Read: "fixed-list";
  readonly item: TItem;
  readonly flat: TFlatArray;
};
type ReadStructTag<TFields> = { readonly __par1Read: "struct"; readonly fields: TFields };
type ReadMapTag<TKey, TVal> = {
  readonly __par1Read: "map";
  readonly key: TKey;
  readonly value: TVal;
};
type ReadDictTag<TVal> = { readonly __par1Read: "dict"; readonly value: TVal };

// Mirrors isPlainDirectNumeric in data/view.ts. A nullable child can still
// use a typed array in batches that carry no validity bitmap. The schema
// alone cannot tell which representation a particular batch will use.
type DirectFlatListArray<TColArray, TItemRead> = [Exclude<TItemRead, null>] extends [number]
  ? [TColArray] extends [never]
    ? never
    : Float16ArrayLike extends TColArray
      ? never
      : TColArray extends
            | Int8Array
            | Uint8Array
            | Int16Array
            | Uint16Array
            | Int32Array
            | Uint32Array
            | Float32Array
            | Float64Array
        ? TColArray
        : never
  : never;

/**
 * Input for one fixed-size list. Numeric items can also come from a compatible typed
 * array.
 */
type FixedListElementValue<TItem> = [Exclude<TItem, null>] extends [never]
  ? readonly TItem[]
  : [Exclude<TItem, null>] extends [number]
    ?
        | readonly TItem[]
        | Int8Array
        | Uint8Array
        | Int16Array
        | Uint16Array
        | Int32Array
        | Uint32Array
        | Float16ArrayLike
        | Float32Array
        | Float64Array
    : [Exclude<TItem, null>] extends [bigint | number]
      ? readonly TItem[] | BigInt64Array | BigUint64Array
      : readonly TItem[];

/** Input for one map. A plain object is also valid when the keys are strings. */
type MapRowValue<TKey, TVal> = [TKey] extends [string]
  ? ReadonlyMap<TKey, TVal> | readonly (readonly [TKey, TVal])[] | Readonly<Record<string, TVal>>
  : ReadonlyMap<TKey, TVal> | readonly (readonly [TKey, TVal])[];

/** A field whose only value is null. It is always nullable. */
export function nullType(): FieldDef<null, never, never, null> {
  return makeFieldDef<null, never, never, null>({ kind: "null" }, true);
}

export {
  /** An all-null field. Equivalent to {@link nullType}. */
  nullType as null,
};

/** A true or false value. The column stores eight values per byte. */
export function boolean(): FieldDef<boolean, never, never, boolean> {
  return makeFieldDef<boolean, never, never, boolean>({ kind: "boolean" });
}

/** A signed integer from -128 to 127, read as a number. */
export function int8(): FieldDef<number, never, Int8Array, number> {
  return makeFieldDef<number, never, Int8Array, number>({ kind: "int8" });
}

/** A signed 16-bit integer, read as a number. */
export function int16(): FieldDef<number, never, Int16Array, number> {
  return makeFieldDef<number, never, Int16Array, number>({ kind: "int16" });
}

/** A signed 32-bit integer, read as a number. */
export function int32(): FieldDef<number, never, Int32Array, number> {
  return makeFieldDef<number, never, Int32Array, number>({ kind: "int32" });
}

/**
 * A signed 64-bit integer. Writes accept a bigint or a safe integer number. Reads
 * return bigint by default, preserving the full range.
 */
export function int64(): FieldDef<bigint | number, never, BigInt64Array, ReadInt64Tag> {
  return makeFieldDef<bigint | number, never, BigInt64Array, ReadInt64Tag>({ kind: "int64" });
}

/** An unsigned integer from 0 to 255, read as a number. */
export function uint8(): FieldDef<number, never, Uint8Array, number> {
  return makeFieldDef<number, never, Uint8Array, number>({ kind: "uint8" });
}

/** An unsigned 16-bit integer, read as a number. */
export function uint16(): FieldDef<number, never, Uint16Array, number> {
  return makeFieldDef<number, never, Uint16Array, number>({ kind: "uint16" });
}

/** An unsigned 32-bit integer, read as a number. */
export function uint32(): FieldDef<number, never, Uint32Array, number> {
  return makeFieldDef<number, never, Uint32Array, number>({ kind: "uint32" });
}

/**
 * An unsigned 64-bit integer. Writes accept a nonnegative bigint or a nonnegative
 * safe integer number. Reads return bigint by default.
 */
export function uint64(): FieldDef<bigint | number, never, BigUint64Array, ReadInt64Tag> {
  return makeFieldDef<bigint | number, never, BigUint64Array, ReadInt64Tag>({ kind: "uint64" });
}

/**
 * A half-precision float. Row inputs are numbers. A `Uint16Array` column supplies
 * raw bits. Reads decode numbers unless `float16` is `"uint16"`.
 */
export function float16(): FieldDef<number, never, Float16ArrayLike | Uint16Array, number> {
  return makeFieldDef<number, never, Float16ArrayLike | Uint16Array, number>({ kind: "float16" });
}

/**
 * A single-precision float. Writing a JavaScript number can round it to 32-bit
 * precision.
 */
export function float32(): FieldDef<number, never, Float32Array, number> {
  return makeFieldDef<number, never, Float32Array, number>({ kind: "float32" });
}

/** A double-precision float with the same precision as a JavaScript number. */
export function float64(): FieldDef<number, never, Float64Array, number> {
  return makeFieldDef<number, never, Float64Array, number>({ kind: "float64" });
}

/** A UTF-8 string with 32-bit byte offsets in memory. Also available as `p.string()`. */
export function utf8(): FieldDef<string, never, never, string> {
  return makeFieldDef<string, never, never, string>({ kind: "utf8" });
}

export {
  /** A UTF-8 string field. Equivalent to {@link utf8}. */
  utf8 as string,
};

/** A UTF-8 string with 64-bit byte offsets in memory. Row values are strings. */
export function largeUtf8(): FieldDef<string, never, never, string> {
  return makeFieldDef<string, never, never, string>({ kind: "large-utf8" });
}

/** Variable-length bytes with 32-bit offsets. Each value is a `Uint8Array`. */
export function binary(): FieldDef<Uint8Array, never, never, Uint8Array> {
  return makeFieldDef<Uint8Array, never, never, Uint8Array>({ kind: "binary" });
}

/** Variable-length bytes with 64-bit offsets. Each value is a `Uint8Array`. */
export function largeBinary(): FieldDef<Uint8Array, never, never, Uint8Array> {
  return makeFieldDef<Uint8Array, never, never, Uint8Array>({ kind: "large-binary" });
}

/**
 * Exactly `byteWidth` bytes per value. A row supplies one `Uint8Array`, while a flat
 * column stores consecutive values without offsets.
 */
export function fixedBinary(byteWidth: number): FieldDef<Uint8Array, never, Uint8Array, Uint8Array> {
  return makeFieldDef<Uint8Array, never, Uint8Array, Uint8Array>({
    kind: "fixed-size-binary",
    byteWidth,
  });
}

const GEOMETRY_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys({
    crs: true,
    layout: true,
  } satisfies Record<keyof GeometryFieldOptions, true>),
);

const GEOGRAPHY_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys({
    crs: true,
    algorithm: true,
    layout: true,
  } satisfies Record<keyof GeographyFieldOptions, true>),
);

const BINARY_LAYOUTS: ReadonlySet<string> = new Set<BinaryLayout>([
  "binary",
  "large-binary",
  "binary-view",
]);

const EDGE_ALGORITHMS: ReadonlySet<string> = new Set<EdgeInterpolationAlgorithm>([
  "spherical",
  "vincenty",
  "thomas",
  "andoyer",
  "karney",
]);

function normalizeGeoCrs(crs: unknown, label: string): string | null {
  if (crs === undefined || crs === null) {
    return null;
  }
  if (typeof crs !== "string") {
    throw new ParquetError("invalid-input", `${label} crs must be a string or null`);
  }
  return crs;
}

function normalizeGeoLayout(layout: unknown, label: string): BinaryLayout | undefined {
  if (layout === undefined) {
    return undefined;
  }
  if (typeof layout !== "string" || !BINARY_LAYOUTS.has(layout)) {
    throw new ParquetError(
      "invalid-input",
      `${label} layout must be "binary", "large-binary", or "binary-view"`,
    );
  }
  return layout === "binary" ? undefined : (layout as BinaryLayout);
}

function normalizeGeoAlgorithm(algorithm: unknown): EdgeInterpolationAlgorithm | null {
  if (algorithm === undefined || algorithm === null) {
    return null;
  }
  if (typeof algorithm !== "string" || !EDGE_ALGORITHMS.has(algorithm)) {
    throw new ParquetError(
      "invalid-input",
      `geography() algorithm must be "spherical", "vincenty", "thomas", "andoyer", "karney", or null`,
    );
  }
  return algorithm as EdgeInterpolationAlgorithm;
}

/**
 * A planar geospatial column storing ISO WKB bytes (`GEOMETRY`). Each value is a
 * `Uint8Array`. The optional CRS defaults to `null` (`OGC:CRS84`).
 */
export function geometry(
  options?: GeometryFieldOptions,
): FieldDef<Uint8Array, never, never, Uint8Array> {
  const opts = snapshotOptionKeys<GeometryFieldOptions>(options, GEOMETRY_OPTION_KEYS, "geometry()");
  const crs = normalizeGeoCrs(opts?.crs, "geometry()");
  const layout = normalizeGeoLayout(opts?.layout, "geometry()");
  return makeFieldDef<Uint8Array, never, never, Uint8Array>({
    kind: "geometry",
    crs,
    ...(layout !== undefined ? { layout } : {}),
  });
}

/**
 * A geodesic geospatial column storing ISO WKB bytes (`GEOGRAPHY`). Each value is
 * a `Uint8Array`. The optional CRS defaults to `null` (`OGC:CRS84`) and the edge
 * interpolation algorithm defaults to `null` (`"spherical"`).
 */
export function geography(
  options?: GeographyFieldOptions,
): FieldDef<Uint8Array, never, never, Uint8Array> {
  const opts = snapshotOptionKeys<GeographyFieldOptions>(
    options,
    GEOGRAPHY_OPTION_KEYS,
    "geography()",
  );
  const crs = normalizeGeoCrs(opts?.crs, "geography()");
  const algorithm = normalizeGeoAlgorithm(opts?.algorithm);
  const layout = normalizeGeoLayout(opts?.layout, "geography()");
  return makeFieldDef<Uint8Array, never, never, Uint8Array>({
    kind: "geography",
    crs,
    algorithm,
    ...(layout !== undefined ? { layout } : {}),
  });
}

/**
 * A UUID supplied as 32 hex digits, a hyphenated UUID string, or 16 bytes. Reads
 * return hyphenated strings by default.
 */
export function uuid(): FieldDef<string | Uint8Array, never, Uint8Array, ReadUuidTag> {
  return makeFieldDef<string | Uint8Array, never, Uint8Array, ReadUuidTag>({ kind: "uuid" });
}

/**
 * A calendar day. Writes accept a signed 32-bit day count since 1970-01-01 or a
 * `Date` rounded down to its UTC day. Reads return the day count by default.
 */
export function date32(): FieldDef<Date | number, never, Int32Array, ReadDate32Tag> {
  return makeFieldDef<Date | number, never, Int32Array, ReadDate32Tag>({ kind: "date32" });
}

/**
 * A date in Unix milliseconds. Writes accept a `Date`, bigint or safe integer. A
 * date64 column reads as bigint by default.
 *
 * Note: Parquet has no native `DATE64` logical type, so `date64` is stored as a
 * physical `INT64` column; pass `requestedSchema` or `schemaHint` when reading
 * back as a typed date.
 */
export function date64(): FieldDef<Date | bigint | number, never, BigInt64Array, ReadTimestampTag> {
  return makeFieldDef<Date | bigint | number, never, BigInt64Array, ReadTimestampTag>({
    kind: "date64",
  });
}

/**
 * Time of day as a number of seconds or milliseconds since midnight.
 *
 * Note: Parquet has no native `TIME(SECOND)` logical type, so `time32("second")`
 * is stored as a physical `INT32` column; pass `requestedSchema` or `schemaHint`
 * when reading back as a typed time.
 */
export function time32(unit: "second" | "millisecond"): FieldDef<number, never, Int32Array, number> {
  return makeFieldDef<number, never, Int32Array, number>({ kind: "time32", unit });
}

/**
 * Time of day in microseconds or nanoseconds since midnight. Writes accept bigint or
 * safe integer counts. Reads return bigint.
 */
export function time64(
  unit: "microsecond" | "nanosecond",
): FieldDef<bigint | number, never, BigInt64Array, bigint> {
  return makeFieldDef<bigint | number, never, BigInt64Array, bigint>({ kind: "time64", unit });
}

/**
 * A timestamp counted from the Unix epoch in `unit`. A `bigint` (or `BigInt64Array`
 * element) supplies a raw count in `unit`, preserving submillisecond precision. A
 * `Date` or `number` supplies Unix milliseconds and is rescaled to `unit` on write
 * and in filter predicates.
 *
 * The optional time zone describes the field. It defaults to `null`. Reads return
 * `bigint` counts unless `timestamps` selects Unix milliseconds (`"number"`) or a
 * `Date` (`"date"`).
 *
 * Note: Parquet has no native `TIMESTAMP(SECOND)` logical type, so
 * `timestamp("second")` is stored as a physical `INT64` column; pass
 * `requestedSchema` or `schemaHint` when reading back as a typed timestamp.
 */
export function timestamp(
  unit: TimeUnit,
  timezone: string | null = null,
): FieldDef<Date | bigint | number, never, BigInt64Array, ReadTimestampTag> {
  return makeFieldDef<Date | bigint | number, never, BigInt64Array, ReadTimestampTag>({
    kind: "timestamp",
    unit,
    timezone,
  });
}

/**
 * Elapsed time in the declared unit. Writes accept a signed bigint or safe integer
 * count. Reads return bigint.
 *
 * Note: Parquet has no native `DURATION` logical type, so `duration` is stored as
 * a physical `INT64` column; pass `requestedSchema` or `schemaHint` when reading
 * back as a typed duration.
 */
export function duration(unit: TimeUnit): FieldDef<bigint | number, never, BigInt64Array, bigint> {
  return makeFieldDef<bigint | number, never, BigInt64Array, bigint>({ kind: "duration", unit });
}

/**
 * A calendar interval supplied as raw bytes. The widths are 4 bytes for
 * `year-month`, 8 for `day-time` and 16 for `month-day-nano`.
 */
export function interval(unit: IntervalUnit): FieldDef<Uint8Array, never, Uint8Array, Uint8Array> {
  return makeFieldDef<Uint8Array, never, Uint8Array, Uint8Array>({ kind: "interval", unit });
}

/**
 * A decimal with up to 9 digits of precision. At scale 2, `"12.34"` and the unscaled
 * integer `1234n` represent the same value. Reads return strings by default.
 */
export function decimal32(
  precision: number,
  scale: number,
): FieldDef<string | number | bigint, never, Int32Array, ReadDecimalTag> {
  return makeFieldDef<string | number | bigint, never, Int32Array, ReadDecimalTag>({
    kind: "decimal32",
    precision,
    scale,
  });
}

/**
 * A decimal with up to 18 digits of precision. At scale 2, `"12.34"` and the
 * unscaled integer `1234n` represent the same value. Reads return strings by
 * default.
 */
export function decimal64(
  precision: number,
  scale: number,
): FieldDef<string | number | bigint, never, BigInt64Array, ReadDecimalTag> {
  return makeFieldDef<string | number | bigint, never, BigInt64Array, ReadDecimalTag>({
    kind: "decimal64",
    precision,
    scale,
  });
}

/**
 * A decimal with up to 38 digits of precision. At scale 2, `"12.34"` and the
 * unscaled integer `1234n` represent the same value. Reads return strings by
 * default. Raw inputs use 16 little-endian bytes per signed integer.
 */
export function decimal128(
  precision: number,
  scale: number,
): FieldDef<string | number | bigint | Uint8Array, never, Uint8Array, ReadDecimalTag> {
  return makeFieldDef<string | number | bigint | Uint8Array, never, Uint8Array, ReadDecimalTag>({
    kind: "decimal128",
    precision,
    scale,
  });
}

/**
 * A decimal with up to 76 digits of precision. At scale 2, `"12.34"` and the
 * unscaled integer `1234n` represent the same value. Reads return strings by
 * default. Raw inputs use 32 little-endian bytes per signed integer.
 */
export function decimal256(
  precision: number,
  scale: number,
): FieldDef<string | number | bigint | Uint8Array, never, Uint8Array, ReadDecimalTag> {
  return makeFieldDef<string | number | bigint | Uint8Array, never, Uint8Array, ReadDecimalTag>({
    kind: "decimal256",
    precision,
    scale,
  });
}

/**
 * A variable-length array of items. `list(int32().nullable())` permits null items,
 * while `list(int32()).nullable()` permits a null list.
 */
export function list<TItem, TItemRead>(
  item: FieldDef<TItem, any, any, TItemRead>,
): FieldDef<readonly TItem[], never, never, ReadListTag<TItemRead>> {
  return makeFieldDef<readonly TItem[], never, never, ReadListTag<TItemRead>>({
    kind: "list",
    item: toField("item", item),
  });
}

/** A variable-length array like {@link list} with 64-bit element offsets in memory. */
export function largeList<TItem, TItemRead>(
  item: FieldDef<TItem, any, any, TItemRead>,
): FieldDef<readonly TItem[], never, never, ReadListTag<TItemRead>> {
  return makeFieldDef<readonly TItem[], never, never, ReadListTag<TItemRead>>({
    kind: "large-list",
    item: toField("item", item),
  });
}

/**
 * Exactly `size` items per list. A flat column of vectors stores consecutive rows
 * with no gaps. For example, a `Float32Array` of length 12 holds four rows of
 * `fixedList(float32(), 3)`.
 *
 * When read as a fixed-size list, a float32 child without a validity bitmap yields a
 * typed subarray per row. Children that need conversion, such as int64, yield
 * ordinary arrays.
 */
export function fixedList<TItem, TItemColArray extends NumericTypedArray, TItemRead>(
  item: FieldDef<TItem, any, TItemColArray, TItemRead>,
  size: number,
): FieldDef<
  FixedListElementValue<TItem>,
  never,
  TItemColArray,
  ReadFixedListTag<TItemRead, DirectFlatListArray<TItemColArray, TItemRead>>
> {
  return makeFieldDef<
    FixedListElementValue<TItem>,
    never,
    TItemColArray,
    ReadFixedListTag<TItemRead, DirectFlatListArray<TItemColArray, TItemRead>>
  >({
    kind: "fixed-size-list",
    item: toField("item", item),
    size,
  });
}

/**
 * A nested object with fields in declaration order. A null struct is distinct from a
 * present object whose children are all null.
 */
export function struct<TFields extends Readonly<Record<string, AnyFieldDef>>>(
  fields: TFields,
): FieldDef<
  { [K in keyof TFields]: TFields[K] extends FieldDef<infer V, any, any, any> ? V : unknown },
  TFields,
  never,
  ReadStructTag<TFields>
> {
  const entries = Object.freeze(Object.entries(fields).map(([name, def]) => toField(name, def)));
  return makeFieldDef<
    { [K in keyof TFields]: TFields[K] extends FieldDef<infer V, any, any, any> ? V : unknown },
    TFields,
    never,
    ReadStructTag<TFields>
  >({
    kind: "struct",
    fields: entries,
  });
}

/**
 * A collection of key-value pairs with non-null keys. Writes accept maps or entry
 * pairs, and plain objects for string keys. Reads produce JavaScript maps.
 *
 * Map keys must be non-nullable; passing a nullable key definition fails both at
 * compile time and at runtime.
 */
export function map<TKey extends {}, TVal, TKeyRead, TValRead>(
  key: FieldDef<TKey, any, any, TKeyRead>,
  value: FieldDef<TVal, any, any, TValRead>,
  options?: MapFieldOptions,
): FieldDef<MapRowValue<TKey, TVal>, never, never, ReadMapTag<TKeyRead, TValRead>> {
  if (key.isNullable) {
    throw new ParquetError("invalid-input", "Map key field must be non-nullable");
  }

  return makeFieldDef<MapRowValue<TKey, TVal>, never, never, ReadMapTag<TKeyRead, TValRead>>({
    kind: "map",
    key: toField("key", key),
    value: toField("value", value),
    keysSorted: options?.keysSorted ?? false,
    entriesName: options?.entriesName ?? "entries",
    ...(options?.entriesMetadata !== undefined
      ? { entriesMetadata: Object.freeze({ ...options.entriesMetadata }) }
      : {}),
  });
}

/**
 * A column whose integer keys refer to a dictionary of values. Row inputs and
 * outputs use the values directly. The key type describes the indices. The writer's
 * `dictionary` option separately controls Parquet page encoding.
 */
export function dict<TVal, TColArray extends NumericTypedArray, TRead>(
  key: DictKeyType,
  value: FieldDef<TVal, any, TColArray, TRead>,
  ordered = false,
): FieldDef<TVal, never, TColArray, ReadDictTag<TRead>> {
  return makeFieldDef<TVal, never, TColArray, ReadDictTag<TRead>>(
    {
      kind: "dictionary",
      key,
      value: value.type,
      ordered,
    },
    value.isNullable,
    value.fieldIdValue,
    value.fieldMetadata,
  );
}

/**
 * Builds an immutable schema from named fields. Writers check inputs against these
 * fields, and readers can request the same schema to validate and type the result.
 *
 * @example
 * ```ts
 * import { p } from "@par1/par1";
 *
 * const events = p.schema({ id: p.int64(), city: p.string().nullable() });
 * const row: p.input<typeof events> = { id: 42, city: null };
 * const bytes = p.writeParquetToBufferSync(events, [row]);
 * const rows: p.output<typeof events>[] = await p.readParquetRows(bytes, {
 *   requestedSchema: events,
 * });
 * type Event = p.infer<typeof events>; // Same as p.output<typeof events>
 * const id: bigint = rows[0]!.id; // 42n
 * ```
 */
export function schema<TFields extends Readonly<Record<string, AnyFieldDef>>>(
  fields: TFields,
  metadata?: Readonly<Record<string, string>>,
): TypedSchema<TFields> {
  const fieldList: Field[] = Object.entries(fields).map(([name, def]) => toField(name, def));
  return registerFrozenSchema(
    Object.freeze({
      fields: Object.freeze(fieldList),
      ...(metadata !== undefined ? { metadata: Object.freeze({ ...metadata }) } : {}),
    }),
  ) as unknown as TypedSchema<TFields>;
}
