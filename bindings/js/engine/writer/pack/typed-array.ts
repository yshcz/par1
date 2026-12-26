import { ParquetError, type DataType, type Field, type NumericTypedArray } from "@par1/core";
import type {
  RawWriteFixedPayload,
  RawWriteFixedSizeListPayload,
} from "../../native/writer-types.js";
import { EMPTY_U8, FLOAT16_CTOR, intervalByteWidth, unwrapDictType } from "./scalar.js";
import { asByteView, isNullableColumnInput, isTypedArrayLike } from "./validity.js";

export type DirectNumericTypedArray =
  | Int8Array
  | Uint8Array
  | Int16Array
  | Uint16Array
  | Int32Array
  | Uint32Array
  | Float32Array
  | Float64Array
  | BigInt64Array
  | BigUint64Array;

export type DirectNumericCtor = new (length: number) => DirectNumericTypedArray;

export function directTypedArrayCtor(kind: DataType["kind"]): DirectNumericCtor | null {
  switch (kind) {
    case "int8":
      return Int8Array;
    case "uint8":
      return Uint8Array;
    case "int16":
      return Int16Array;
    case "uint16":
      return Uint16Array;
    case "int32":
      return Int32Array;
    case "uint32":
      return Uint32Array;
    case "float32":
      return Float32Array;
    case "float64":
      return Float64Array;
    case "int64":
      return BigInt64Array;
    case "uint64":
      return BigUint64Array;
    default:
      return null;
  }
}

/** Returns `true` when `input` is a zero-stride TypedArray whose row count must be inferred from sibling columns. */
export function isZeroWidthTypedInput(field: Field, input: unknown): boolean {
  const ty = unwrapDictType(field.type);
  const raw = isNullableColumnInput(input) ? input.values : input;
  if (!isTypedArrayLike(raw)) {
    return false;
  }

  return (
    (ty.kind === "fixed-size-binary" && ty.byteWidth === 0) ||
    (ty.kind === "fixed-size-list" && ty.size === 0)
  );
}

/** Returns the element stride per row for flat TypedArray inputs, or `null` when unsupported. */
export function fixedTypedStride(ty: DataType): number | null {
  const inner = unwrapDictType(ty);
  if (inner.kind === "fixed-size-list") {
    const child = unwrapDictType(inner.item.type);
    const childStride = fixedTypedStride(child);
    return childStride === null ? null : inner.size * childStride;
  }

  switch (inner.kind) {
    case "int8":
    case "uint8":
    case "int16":
    case "uint16":
    case "float16":
    case "int32":
    case "date32":
    case "time32":
    case "decimal32":
    case "uint32":
    case "float32":
    case "int64":
    case "date64":
    case "time64":
    case "timestamp":
    case "duration":
    case "decimal64":
    case "uint64":
    case "float64":
      return 1;
    case "fixed-size-binary":
      return inner.byteWidth;
    case "uuid":
    case "decimal128":
      return 16;
    case "decimal256":
      return 32;
    case "interval":
      return intervalByteWidth(inner.unit);
    default:
      return null;
  }
}

/** Slices a flat TypedArray input to row range `[start, end)` using the schema's element stride. */
export function sliceTypedArray(
  arr: NumericTypedArray,
  targetType: DataType,
  start: number,
  end: number,
): NumericTypedArray {
  const stride = fixedTypedStride(targetType) ?? 1;
  return stride === 0
    ? arr
    : (arr.subarray(start * stride, end * stride) as NumericTypedArray);
}

/** Validates and packs a flat TypedArray directly into a fixed or fixed-size-list write payload. */
export function packTypedArrayDirect(
  arr: NumericTypedArray,
  targetType: DataType,
  validity: Uint8Array | null,
  expectedRows?: number,
): RawWriteFixedPayload | RawWriteFixedSizeListPayload {
  const ty = unwrapDictType(targetType);

  if (ty.kind === "fixed-size-list") {
    const listSize = ty.size;
    if (listSize === 0) {
      if (arr.byteLength !== 0) {
        throw new ParquetError(
          "invalid-input",
          `Zero-length fixed-size-list expects an empty TypedArray (got ${arr.byteLength} bytes)`,
        );
      }
      if (expectedRows === undefined) {
        throw new ParquetError(
          "invalid-input",
          "Zero-length fixed-size-list requires explicit row count via array input or another column",
        );
      }

      return {
        kind: "fixedSizeList",
        length: expectedRows,
        validity,
        listSize: 0,
        values: packTypedArrayDirect(arr, ty.item.type, null, 0),
      };
    }

    const childPayload = packTypedArrayDirect(arr, ty.item.type, null);
    if (childPayload.length % listSize !== 0) {
      throw new ParquetError(
        "invalid-input",
        `Flat TypedArray length (${childPayload.length}) is not divisible by fixed-size-list size (${listSize})`,
      );
    }

    return {
      kind: "fixedSizeList",
      length: childPayload.length / listSize,
      validity,
      listSize,
      values: childPayload,
    };
  }

  const bytes = asByteView(arr);

  switch (ty.kind) {
    case "int8":
      if (!(arr instanceof Int8Array)) {
        throw new ParquetError("invalid-input", "Expected Int8Array for int8 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "uint8":
      if (!(arr instanceof Uint8Array)) {
        throw new ParquetError("invalid-input", "Expected Uint8Array for uint8 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "int16":
      if (!(arr instanceof Int16Array)) {
        throw new ParquetError("invalid-input", "Expected Int16Array for int16 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "uint16":
      if (!(arr instanceof Uint16Array)) {
        throw new ParquetError("invalid-input", "Expected Uint16Array for uint16 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "float16":
      if (
        !(arr instanceof Uint16Array) &&
        !(FLOAT16_CTOR !== undefined && arr instanceof FLOAT16_CTOR)
      ) {
        throw new ParquetError(
          "invalid-input",
          "Expected Float16Array or Uint16Array (raw IEEE-754 bits) for float16 column",
        );
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "int32":
    case "date32":
    case "time32":
    case "decimal32":
      if (!(arr instanceof Int32Array)) {
        throw new ParquetError("invalid-input", `Expected Int32Array for ${ty.kind} column`);
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "uint32":
      if (!(arr instanceof Uint32Array)) {
        throw new ParquetError("invalid-input", "Expected Uint32Array for uint32 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "float32":
      if (!(arr instanceof Float32Array)) {
        throw new ParquetError("invalid-input", "Expected Float32Array for float32 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "int64":
    case "date64":
    case "time64":
    case "timestamp":
    case "duration":
    case "decimal64":
      if (!(arr instanceof BigInt64Array)) {
        throw new ParquetError("invalid-input", `Expected BigInt64Array for ${ty.kind} column`);
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "uint64":
      if (!(arr instanceof BigUint64Array)) {
        throw new ParquetError("invalid-input", "Expected BigUint64Array for uint64 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "float64":
      if (!(arr instanceof Float64Array)) {
        throw new ParquetError("invalid-input", "Expected Float64Array for float64 column");
      }
      return { kind: "fixed", length: arr.length, validity, data: bytes };

    case "fixed-size-binary":
    case "uuid":
    case "decimal128":
    case "decimal256":
    case "interval": {
      if (!(arr instanceof Uint8Array)) {
        throw new ParquetError("invalid-input", `Expected Uint8Array for ${ty.kind} column`);
      }

      const width = fixedTypedStride(ty) ?? 0;
      if (width === 0) {
        if (bytes.byteLength !== 0) {
          throw new ParquetError(
            "invalid-input",
            `Zero-width fixed-size-binary expects an empty Uint8Array (got ${bytes.byteLength} bytes)`,
          );
        }
        return { kind: "fixed", length: expectedRows ?? 0, validity, data: EMPTY_U8 };
      }

      if (bytes.byteLength % width !== 0) {
        throw new ParquetError(
          "invalid-input",
          `Uint8Array byte length (${bytes.byteLength}) is not a multiple of ${ty.kind} width (${width})`,
        );
      }

      return { kind: "fixed", length: bytes.byteLength / width, validity, data: bytes };
    }

    default:
      throw new ParquetError(
        "invalid-input",
        `Direct TypedArray input is not supported for schema type ${ty.kind}`,
      );
  }
}
