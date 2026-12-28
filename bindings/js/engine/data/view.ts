import {
  ParquetError,
  type BinaryColumnView,
  type BooleanColumnView,
  type ColumnView,
  type DataType,
  type DecimalColumnView,
  type DictColumnView,
  type DictKeyType,
  type FixedBinaryColumnView,
  type FixedSizeListView,
  type IntervalUnit,
  type ListColumnView,
  type MapColumnView,
  type MaterializeOptions,
  type NullColumnView,
  type NumericTypedArray,
  type PrimitiveColumnType,
  type PrimitiveColumnView,
  type StructColumnView,
  type TimeUnit,
  type Utf8ColumnView,
} from "@par1/core";
import { BINARY_SOURCE_TYPE_SYMBOL } from "@par1/core/internal";
import type { RawColumnPayload } from "../native/reader-types.js";
import {
  buildValidity,
  isValidIndex,
  resolveBuf,
  setOwnProperty,
  toOffsetsView,
  toTypedArray,
  toUint8View,
} from "./buffer.js";
import {
  HAS_FLOAT16_ARRAY,
  convertInt64,
  convertTimestamp,
  createNodeBufferView,
  decodeFloat16,
  decodeUtf8Array,
  decodeUtf8At,
  formatDecimal,
  formatUuid,
  isBitValid,
  readOffset,
  readPackedBool,
  readSignedLEBigInt,
} from "./decode.js";

export const DICT_CACHE_SYMBOL: unique symbol = Symbol("par1.dictCache");
export const UTF8_BUF_SYMBOL: unique symbol = Symbol("par1.utf8Buf");
export const INTERVAL_WIDTH_SYMBOL: unique symbol = Symbol("par1.intervalWidth");

export type InternalDictView = DictColumnView & {
  readonly [DICT_CACHE_SYMBOL]: (options?: MaterializeOptions) => unknown[];
};

export interface InternalUtf8View extends Utf8ColumnView {
  readonly [UTF8_BUF_SYMBOL]: Buffer | null;
}

export type InternalPrimitiveView = PrimitiveColumnView & {
  readonly [INTERVAL_WIDTH_SYMBOL]?: number | undefined;
};

/**
 * These elements already have their JavaScript value in every conversion mode.
 * Direct access also requires a separate check for a validity bitmap.
 * The fixed-size list inference in DirectFlatListArray mirrors this set.
 */
export function isPlainDirectNumeric(col: PrimitiveColumnView): boolean {
  return (
    col.type === "int8" ||
    col.type === "int16" ||
    col.type === "int32" ||
    col.type === "uint8" ||
    col.type === "uint16" ||
    col.type === "uint32" ||
    col.type === "float32" ||
    col.type === "float64" ||
    col.type === "time32"
  );
}

/** Materializes (with caching) the dictionary entries table for a {@link DictColumnView}. */
export function getDictCache(col: DictColumnView, options?: MaterializeOptions): unknown[] {
  return (col as InternalDictView)[DICT_CACHE_SYMBOL](options);
}

export function buildPrimitiveView(
  typeTag: PrimitiveColumnType,
  length: number,
  nullCount: number,
  values: NumericTypedArray,
  validity: Uint8Array | null,
  unit: TimeUnit | IntervalUnit | undefined,
  timezone: string | null | undefined,
  intervalByteWidth: number | undefined,
): InternalPrimitiveView {
  let at: (index: number, options?: MaterializeOptions) => unknown;
  let toArray: (options?: MaterializeOptions) => unknown[];

  if (typeTag === "int64" || typeTag === "uint64") {
    const arr = values as BigInt64Array | BigUint64Array;

    at = (index, options) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return convertInt64(arr[index]!, options?.int64 ?? "bigint");
    };

    toArray = (options) => {
      const mode = options?.int64 ?? "bigint";
      const out = new Array<unknown>(length);

      if (validity === null) {
        if (mode === "bigint") {
          for (let i = 0; i < length; i += 1) out[i] = arr[i]!;
        } else {
          for (let i = 0; i < length; i += 1) out[i] = convertInt64(arr[i]!, mode);
        }
      } else {
        for (let i = 0; i < length; i += 1) {
          out[i] = isBitValid(validity, i) ? convertInt64(arr[i]!, mode) : null;
        }
      }

      return out;
    };
  } else if (typeTag === "timestamp") {
    const arr = values as BigInt64Array;
    const tsUnit: TimeUnit = (unit as TimeUnit | undefined) ?? "microsecond";

    at = (index, options) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return convertTimestamp(arr[index]!, tsUnit, options?.timestamps ?? "bigint");
    };

    toArray = (options) => {
      const mode = options?.timestamps ?? "bigint";
      const out = new Array<unknown>(length);

      if (validity === null) {
        for (let i = 0; i < length; i += 1) out[i] = convertTimestamp(arr[i]!, tsUnit, mode);
      } else {
        for (let i = 0; i < length; i += 1) {
          out[i] = isBitValid(validity, i) ? convertTimestamp(arr[i]!, tsUnit, mode) : null;
        }
      }

      return out;
    };
  } else if (typeTag === "date32") {
    const arr = values as Int32Array;

    at = (index, options) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;

      const days = arr[index]!;
      return options?.timestamps === "date" ? new Date(days * 86_400_000) : days;
    };

    toArray = (options) => {
      const asDate = options?.timestamps === "date";
      const out = new Array<unknown>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else {
          const days = arr[i]!;
          out[i] = asDate ? new Date(days * 86_400_000) : days;
        }
      }

      return out;
    };
  } else if (typeTag === "date64") {
    const arr = values as BigInt64Array;

    at = (index, options) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;

      const ms = arr[index]!;
      const mode = options?.timestamps ?? "bigint";
      if (mode === "date") return new Date(Number(ms));
      if (mode === "number") return Number(ms);
      return ms;
    };

    toArray = (options) => {
      const mode = options?.timestamps ?? "bigint";
      const out = new Array<unknown>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else {
          const ms = arr[i]!;
          out[i] = mode === "date" ? new Date(Number(ms)) : mode === "number" ? Number(ms) : ms;
        }
      }

      return out;
    };
  } else if (typeTag === "float16") {
    const u16Fallback = !HAS_FLOAT16_ARRAY ? (values as Uint16Array) : null;
    const rawU16 =
      u16Fallback ?? new Uint16Array(values.buffer, values.byteOffset, length);
    const nativeF16 = u16Fallback === null ? (values as ArrayLike<number>) : null;

    at = (index, options) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      if (options?.float16 === "uint16") return rawU16[index]!;
      return u16Fallback !== null ? decodeFloat16(u16Fallback[index]!) : Number(nativeF16![index]!);
    };

    toArray = (options) => {
      const asBits = options?.float16 === "uint16";
      const out = new Array<unknown>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else if (asBits) {
          out[i] = rawU16[i]!;
        } else {
          out[i] =
            u16Fallback !== null ? decodeFloat16(u16Fallback[i]!) : Number(nativeF16![i]!);
        }
      }

      return out;
    };
  } else if (typeTag === "interval") {
    const rawBytes = values as Uint8Array;
    const width = intervalByteWidth ?? (length > 0 ? rawBytes.byteLength / length : 0);

    at = (index) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;

      const start = index * width;
      return rawBytes.subarray(start, start + width);
    };

    toArray = () => {
      const out = new Array<unknown>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else {
          const start = i * width;
          out[i] = rawBytes.subarray(start, start + width);
        }
      }

      return out;
    };
  } else {
    const arr = values as ArrayLike<number | bigint>;

    at = (index) => {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return arr[index];
    };

    toArray = () => {
      const out = new Array<unknown>(length);

      if (validity === null) {
        for (let i = 0; i < length; i += 1) out[i] = arr[i];
      } else {
        for (let i = 0; i < length; i += 1) {
          out[i] = isBitValid(validity, i) ? arr[i] : null;
        }
      }

      return out;
    };
  }

  return {
    kind: "primitive",
    type: typeTag,
    length,
    nullCount,
    values,
    validity,
    unit,
    timezone,
    [INTERVAL_WIDTH_SYMBOL]: intervalByteWidth,
    at,
    toArray,
  } as InternalPrimitiveView;
}

export function buildBooleanView(
  length: number,
  nullCount: number,
  values: Uint8Array,
  validity: Uint8Array | null,
): BooleanColumnView {
  return {
    kind: "boolean",
    length,
    nullCount,
    values,
    validity,

    at(index: number): boolean | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return readPackedBool(values, index);
    },

    toArray(): (boolean | null)[] {
      const out = new Array<boolean | null>(length);

      if (validity === null) {
        for (let i = 0; i < length; i += 1) out[i] = readPackedBool(values, i);
      } else {
        for (let i = 0; i < length; i += 1) {
          out[i] = isBitValid(validity, i) ? readPackedBool(values, i) : null;
        }
      }

      return out;
    },
  };
}

export function buildFixedBinaryView(
  kind: "fixedSizeBinary" | "uuid",
  length: number,
  nullCount: number,
  byteWidth: number,
  data: Uint8Array,
  validity: Uint8Array | null,
): FixedBinaryColumnView {
  const isUuid = kind === "uuid";

  return {
    kind,
    length,
    nullCount,
    byteWidth,
    data,
    validity,

    at(index: number, options?: MaterializeOptions): Uint8Array | string | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;

      const start = index * byteWidth;
      if (isUuid && (options?.uuid ?? "string") === "string") {
        return formatUuid(data, start);
      }
      return data.subarray(start, start + byteWidth);
    },

    toArray(options?: MaterializeOptions): (Uint8Array | string | null)[] {
      const asString = isUuid && (options?.uuid ?? "string") === "string";
      const out = new Array<Uint8Array | string | null>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else {
          const start = i * byteWidth;
          out[i] = asString ? formatUuid(data, start) : data.subarray(start, start + byteWidth);
        }
      }

      return out;
    },
  } as FixedBinaryColumnView;
}

export function buildDecimalView(
  length: number,
  nullCount: number,
  precision: number,
  scale: number,
  byteWidth: number,
  data: Int32Array | BigInt64Array | Uint8Array,
  validity: Uint8Array | null,
): DecimalColumnView {
  const rawBytes =
    data instanceof Uint8Array
      ? data
      : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);

  const readUnscaled = (index: number): bigint => {
    if (data instanceof Int32Array) return BigInt(data[index]!);
    if (data instanceof BigInt64Array) return data[index]!;
    return readSignedLEBigInt(data, index * byteWidth, byteWidth);
  };

  return {
    kind: "decimal",
    length,
    nullCount,
    precision,
    scale,
    byteWidth,
    data,
    validity,

    at(index: number, options?: MaterializeOptions) {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;

      const mode = options?.decimal ?? "string";
      if (mode === "raw") {
        const start = index * byteWidth;
        return rawBytes.subarray(start, start + byteWidth);
      }
      return formatDecimal(readUnscaled(index), scale, mode);
    },

    toArray(options?: MaterializeOptions) {
      const mode = options?.decimal ?? "string";
      const out = new Array<string | number | bigint | Uint8Array | null>(length);

      for (let i = 0; i < length; i += 1) {
        if (!isBitValid(validity, i)) {
          out[i] = null;
        } else if (mode === "raw") {
          const start = i * byteWidth;
          out[i] = rawBytes.subarray(start, start + byteWidth);
        } else {
          out[i] = formatDecimal(readUnscaled(i), scale, mode);
        }
      }

      return out;
    },
  };
}

export function buildUtf8View(
  length: number,
  nullCount: number,
  data: Uint8Array,
  offsets: Int32Array | BigInt64Array,
  isAscii: boolean,
  validity: Uint8Array | null,
  nodeBuf: Buffer | null,
): InternalUtf8View {
  return {
    kind: "utf8",
    length,
    nullCount,
    data,
    offsets,
    isAscii,
    validity,
    [UTF8_BUF_SYMBOL]: nodeBuf,

    at(index: number): string | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      return decodeUtf8At(data, offsets, validity, index, nodeBuf);
    },

    toArray(): (string | null)[] {
      return decodeUtf8Array(data, offsets, validity, isAscii, length, nodeBuf);
    },
  };
}

export function getBinarySourceType(col: BinaryColumnView): DataType | undefined {
  const value = (col as unknown as Record<symbol, unknown>)[BINARY_SOURCE_TYPE_SYMBOL];
  if (
    typeof value === "object" &&
    value !== null &&
    ((value as DataType).kind === "geometry" || (value as DataType).kind === "geography")
  ) {
    return value as DataType;
  }
  return undefined;
}

export function buildBinaryView(
  length: number,
  nullCount: number,
  data: Uint8Array,
  offsets: Int32Array | BigInt64Array,
  validity: Uint8Array | null,
  sourceType?: DataType,
): BinaryColumnView {
  const view: BinaryColumnView = {
    kind: "binary",
    length,
    nullCount,
    data,
    offsets,
    validity,

    at(index: number): Uint8Array | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return data.subarray(readOffset(offsets, index), readOffset(offsets, index + 1));
    },

    toArray(): (Uint8Array | null)[] {
      const out = new Array<Uint8Array | null>(length);

      for (let i = 0; i < length; i += 1) {
        out[i] = isBitValid(validity, i)
          ? data.subarray(readOffset(offsets, i), readOffset(offsets, i + 1))
          : null;
      }

      return out;
    },
  };

  if (
    sourceType !== undefined &&
    (sourceType.kind === "geometry" || sourceType.kind === "geography")
  ) {
    Object.defineProperty(view, BINARY_SOURCE_TYPE_SYMBOL, {
      value: sourceType,
      enumerable: false,
      writable: false,
      configurable: false,
    });
  }

  return view;
}

export function buildDictView(
  length: number,
  nullCount: number,
  keyType: DictKeyType,
  keys: NumericTypedArray,
  dictionary: ColumnView,
  validity: Uint8Array | null,
  sharedGetEntries?: (options?: MaterializeOptions) => unknown[],
): InternalDictView {
  let cachedKey = "";
  let cachedDict: unknown[] | null = null;

  const getDictEntries =
    sharedGetEntries ??
    ((options?: MaterializeOptions): unknown[] => {
      const sig = options
        ? `${options.int64 ?? ""}|${options.timestamps ?? ""}|${options.decimal ?? ""}|${options.float16 ?? ""}|${options.uuid ?? ""}`
        : "";

      if (cachedDict === null || cachedKey !== sig) {
        cachedKey = sig;
        const entries = dictionary.toArray(options);
        cachedDict = entries;
        return entries;
      }

      return cachedDict;
    });

  return {
    kind: "dictionary",
    length,
    nullCount,
    keyType,
    keys,
    dictionary,
    validity,
    [DICT_CACHE_SYMBOL]: getDictEntries,

    at(index: number, options?: MaterializeOptions): unknown {
      if (!isValidIndex(index, length)) return undefined;
      if (!isBitValid(validity, index)) return null;
      return dictionary.at(Number(keys[index]!), options);
    },

    toArray(options?: MaterializeOptions): unknown[] {
      const dict = getDictEntries(options);
      const out = new Array<unknown>(length);

      if (validity === null) {
        for (let i = 0; i < length; i += 1) out[i] = dict[Number(keys[i]!)];
      } else {
        for (let i = 0; i < length; i += 1) {
          out[i] = isBitValid(validity, i) ? dict[Number(keys[i]!)] : null;
        }
      }

      return out;
    },
  } as InternalDictView;
}

export function buildFixedSizeListView(
  length: number,
  nullCount: number,
  listSize: number,
  values: ColumnView,
  validity: Uint8Array | null,
): FixedSizeListView {
  const fastFlatPrimitive =
    values.kind === "primitive" && values.validity === null && isPlainDirectNumeric(values);

  const readRow = (index: number, options?: MaterializeOptions): unknown => {
    if (!isBitValid(validity, index)) return null;

    const start = index * listSize;
    if (fastFlatPrimitive) {
      return (values as PrimitiveColumnView).values.subarray(start, start + listSize);
    }

    const items = new Array<unknown>(listSize);
    for (let j = 0; j < listSize; j += 1) {
      items[j] = values.at(start + j, options);
    }

    return items;
  };

  return {
    kind: "fixedSizeList",
    length,
    nullCount,
    listSize,
    values,
    validity,

    at(index: number, options?: MaterializeOptions): unknown {
      if (!isValidIndex(index, length)) return undefined;
      return readRow(index, options);
    },

    toArray(options?: MaterializeOptions): unknown[] {
      const out = new Array<unknown>(length);

      for (let i = 0; i < length; i += 1) {
        out[i] = readRow(i, options);
      }

      return out;
    },
  };
}

export function buildListView(
  length: number,
  nullCount: number,
  offsets: Int32Array | BigInt64Array,
  sizes: Int32Array | BigInt64Array | undefined,
  values: ColumnView,
  validity: Uint8Array | null,
): ListColumnView {
  const readRow = (index: number, options?: MaterializeOptions): unknown[] | null => {
    if (!isBitValid(validity, index)) return null;

    const start = readOffset(offsets, index);
    const end =
      sizes !== undefined ? start + readOffset(sizes, index) : readOffset(offsets, index + 1);
    const count = end - start;
    const items = new Array<unknown>(count);

    for (let j = 0; j < count; j += 1) {
      items[j] = values.at(start + j, options);
    }

    return items;
  };

  return {
    kind: "list",
    length,
    nullCount,
    offsets,
    sizes,
    values,
    validity,

    at(index: number, options?: MaterializeOptions): unknown[] | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      return readRow(index, options);
    },

    toArray(options?: MaterializeOptions): (unknown[] | null)[] {
      const out = new Array<unknown[] | null>(length);

      for (let i = 0; i < length; i += 1) {
        out[i] = readRow(i, options);
      }

      return out;
    },
  };
}

export function buildStructView(
  length: number,
  nullCount: number,
  fieldNames: readonly string[],
  childViews: readonly ColumnView[],
  validity: Uint8Array | null,
): StructColumnView {
  const fieldsMap: Record<string, ColumnView> = Object.create(null) as Record<string, ColumnView>;
  let hasProtoField = false;

  for (let i = 0; i < fieldNames.length; i += 1) {
    const name = fieldNames[i]!;
    if (name === "__proto__") {
      hasProtoField = true;
    }
    fieldsMap[name] = childViews[i]!;
  }

  const readRow = (index: number, options?: MaterializeOptions): Record<string, unknown> | null => {
    if (!isBitValid(validity, index)) return null;

    const rec: Record<string, unknown> = {};
    if (hasProtoField) {
      for (let i = 0; i < fieldNames.length; i += 1) {
        setOwnProperty(rec, fieldNames[i]!, childViews[i]!.at(index, options));
      }
    } else {
      for (let i = 0; i < fieldNames.length; i += 1) {
        rec[fieldNames[i]!] = childViews[i]!.at(index, options);
      }
    }

    return rec;
  };

  return {
    kind: "struct",
    length,
    nullCount,
    fields: Object.freeze(fieldsMap),
    fieldNames: Object.freeze([...fieldNames]),
    validity,

    at(index: number, options?: MaterializeOptions): Record<string, unknown> | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      return readRow(index, options);
    },

    toArray(options?: MaterializeOptions): (Record<string, unknown> | null)[] {
      const out = new Array<Record<string, unknown> | null>(length);

      for (let i = 0; i < length; i += 1) {
        out[i] = readRow(i, options);
      }

      return out;
    },
  };
}

export function buildMapView(
  length: number,
  nullCount: number,
  offsets: Int32Array | BigInt64Array,
  keys: ColumnView,
  values: ColumnView,
  validity: Uint8Array | null,
): MapColumnView {
  const readRow = (
    index: number,
    options?: MaterializeOptions,
  ): Map<unknown, unknown> | null => {
    if (!isBitValid(validity, index)) return null;

    const start = readOffset(offsets, index);
    const end = readOffset(offsets, index + 1);
    const map = new Map<unknown, unknown>();

    for (let j = start; j < end; j += 1) {
      map.set(keys.at(j, options), values.at(j, options));
    }

    return map;
  };

  return {
    kind: "map",
    length,
    nullCount,
    offsets,
    keys,
    values,
    validity,

    at(index: number, options?: MaterializeOptions): Map<unknown, unknown> | null | undefined {
      if (!isValidIndex(index, length)) return undefined;
      return readRow(index, options);
    },

    toArray(options?: MaterializeOptions): (Map<unknown, unknown> | null)[] {
      const out = new Array<Map<unknown, unknown> | null>(length);

      for (let i = 0; i < length; i += 1) {
        out[i] = readRow(i, options);
      }

      return out;
    },
  };
}

/** Reconstructs one JS {@link ColumnView} from a raw native column payload. */
export function buildColumnView(
  raw: RawColumnPayload,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
  schemaType?: DataType,
): ColumnView {
  const length = raw.length;
  const nullCount = raw.nullCount;
  const validity = buildValidity(raw.validity, slab, externals);

  switch (raw.kind) {
    case "null": {
      const view: NullColumnView = {
        kind: "null",
        length,
        nullCount: length,
        validity: null,

        at(index: number): null | undefined {
          return isValidIndex(index, length) ? null : undefined;
        },

        toArray(): null[] {
          return new Array<null>(length).fill(null);
        },
      };

      return view;
    }

    case "boolean":
      return buildBooleanView(length, nullCount, toUint8View(raw.values, slab, externals), validity);

    case "fixed": {
      const typeTag = raw.typeTag;
      const byteWidth = raw.byteWidth;
      const valRef = raw.values;

      if (typeTag === "fixed-size-binary" || typeTag === "uuid") {
        return buildFixedBinaryView(
          typeTag === "uuid" ? "uuid" : "fixedSizeBinary",
          length,
          nullCount,
          byteWidth,
          toUint8View(valRef, slab, externals),
          validity,
        );
      }

      if (
        typeTag === "decimal32" ||
        typeTag === "decimal64" ||
        typeTag === "decimal128" ||
        typeTag === "decimal256"
      ) {
        const r = resolveBuf(valRef, slab, externals);
        const data: Int32Array | BigInt64Array | Uint8Array =
          typeTag === "decimal32"
            ? new Int32Array(r.buffer, r.byteOffset, r.byteLength / 4)
            : typeTag === "decimal64"
              ? new BigInt64Array(r.buffer, r.byteOffset, r.byteLength / 8)
              : new Uint8Array(r.buffer, r.byteOffset, r.byteLength);

        return buildDecimalView(
          length,
          nullCount,
          raw.precision ?? 0,
          raw.scale ?? 0,
          byteWidth,
          data,
          validity,
        );
      }

      const values = toTypedArray(typeTag, valRef, slab, externals);

      return buildPrimitiveView(
        typeTag,
        length,
        nullCount,
        values,
        validity,
        raw.unit,
        raw.timezone,
        typeTag === "interval" ? byteWidth : undefined,
      );
    }

    case "utf8": {
      const data = toUint8View(raw.data, slab, externals);
      const offsets = toOffsetsView(raw.offsets, raw.offsetWidth, slab, externals);

      return buildUtf8View(
        length,
        nullCount,
        data,
        offsets,
        raw.isAscii === true,
        validity,
        createNodeBufferView(data),
      );
    }

    case "binary": {
      const data = toUint8View(raw.data, slab, externals);
      const offsets = toOffsetsView(raw.offsets, raw.offsetWidth, slab, externals);
      return buildBinaryView(length, nullCount, data, offsets, validity, schemaType);
    }

    case "dictionary": {
      const keys = toTypedArray(raw.keyType, raw.keys, slab, externals);
      const dictValType = schemaType?.kind === "dictionary" ? schemaType.value : schemaType;
      const dictionary = buildColumnView(raw.dictionary, slab, externals, dictValType);
      return buildDictView(length, nullCount, raw.keyType, keys, dictionary, validity);
    }

    case "fixedSizeList": {
      const itemType = schemaType?.kind === "fixed-size-list" ? schemaType.item.type : undefined;
      const values = buildColumnView(raw.values, slab, externals, itemType);
      return buildFixedSizeListView(length, nullCount, raw.listSize, values, validity);
    }

    case "list": {
      const offsets = toOffsetsView(raw.offsets, raw.offsetWidth, slab, externals);
      const itemType =
        schemaType?.kind === "list" || schemaType?.kind === "large-list"
          ? schemaType.item.type
          : undefined;
      const values = buildColumnView(raw.values, slab, externals, itemType);
      return buildListView(length, nullCount, offsets, undefined, values, validity);
    }

    case "listView": {
      const offsets = toOffsetsView(raw.offsets, raw.offsetWidth, slab, externals);
      const sizes = toOffsetsView(raw.sizes, raw.offsetWidth, slab, externals);
      const itemType =
        schemaType?.kind === "list-view" || schemaType?.kind === "large-list-view"
          ? schemaType.item.type
          : undefined;
      const values = buildColumnView(raw.values, slab, externals, itemType);
      return buildListView(length, nullCount, offsets, sizes, values, validity);
    }

    case "struct": {
      const schemaFields = schemaType?.kind === "struct" ? schemaType.fields : undefined;
      const childViews = raw.fields.map((f, i) =>
        buildColumnView(f, slab, externals, schemaFields?.[i]?.type),
      );
      return buildStructView(length, nullCount, raw.fieldNames, childViews, validity);
    }

    case "map": {
      const offsets = toOffsetsView(raw.offsets, raw.offsetWidth, slab, externals);
      const keyType = schemaType?.kind === "map" ? schemaType.key.type : undefined;
      const valType = schemaType?.kind === "map" ? schemaType.value.type : undefined;
      const keys = buildColumnView(raw.keys, slab, externals, keyType);
      const values = buildColumnView(raw.values, slab, externals, valType);
      return buildMapView(length, nullCount, offsets, keys, values, validity);
    }

    default: {
      const unexpected: never = raw;
      throw new ParquetError(
        "general",
        `Unsupported native column kind ${JSON.stringify((unexpected as { kind?: unknown }).kind)}`,
      );
    }
  }
}
