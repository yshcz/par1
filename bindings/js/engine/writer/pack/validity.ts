import { ParquetError, type ColumnView, type NumericTypedArray } from "@par1/core";
import { sliceBitmap } from "@par1/core/internal";
import type { NullableColumnInput } from "../types.js";

// Input type guards and zero-copy byte-view helpers shared across writer packers.

/** Reinterprets any `ArrayBufferView` as a zero-copy `Uint8Array` byte view. */
export function asByteView(view: ArrayBufferView): Uint8Array {
  if (view instanceof Uint8Array && view.constructor === Uint8Array) {
    return view;
  }
  return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
}

/** Type guard matching any TypedArray (including `Float16Array`) while excluding `DataView`. */
export function isTypedArrayLike(val: unknown): val is NumericTypedArray {
  return ArrayBuffer.isView(val) && !(val instanceof DataView);
}

/** Type guard identifying a reader {@link ColumnView}. */
export function isColumnView(val: unknown): val is ColumnView {
  return (
    typeof val === "object" &&
    val !== null &&
    typeof (val as { kind?: unknown }).kind === "string" &&
    typeof (val as { at?: unknown }).at === "function" &&
    typeof (val as { toArray?: unknown }).toArray === "function" &&
    typeof (val as { length?: unknown }).length === "number"
  );
}

/** Type guard identifying a `{ values, validity }` {@link NullableColumnInput}. */
export function isNullableColumnInput(val: unknown): val is NullableColumnInput {
  if (
    typeof val !== "object" ||
    val === null ||
    Array.isArray(val) ||
    ArrayBuffer.isView(val) ||
    isColumnView(val) ||
    !Object.hasOwn(val, "values")
  ) {
    return false;
  }

  const keys = Object.keys(val);
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i]!;
    if (k !== "values" && k !== "validity") {
      return false;
    }
  }

  const inner = (val as { values?: unknown }).values;
  return Array.isArray(inner) || isTypedArrayLike(inner);
}

// LSB-first packed validity bitmap utilities.

/** Returns `true` if bit `index` is set (valid) in an LSB-first packed bitmap. */
export function isBitSet(validity: Uint8Array, index: number): boolean {
  return ((validity[index >>> 3]! >>> (index & 7)) & 1) !== 0;
}

function hasNullBit(bitmap: Uint8Array, length: number): boolean {
  const fullBytes = length >>> 3;
  for (let i = 0; i < fullBytes; i += 1) {
    if ((bitmap[i] ?? 0) !== 0xff) {
      return true;
    }
  }

  const rem = length & 7;
  if (rem !== 0) {
    const mask = (1 << rem) - 1;
    if (((bitmap[fullBytes] ?? 0) & mask) !== mask) {
      return true;
    }
  }

  return false;
}

/**
 * Slices a reader {@link ColumnView} validity bitmap to `[offset, offset + length)`,
 * validating bitmap type/length and collapsing all-valid windows to `null`.
 */
export function sliceViewValidity(
  validity: Uint8Array | null,
  offset: number,
  length: number,
  viewLength: number,
): Uint8Array | null {
  if (validity === null) {
    return null;
  }
  if (!(validity instanceof Uint8Array)) {
    throw new ParquetError("invalid-input", "ColumnView validity must be a Uint8Array or null");
  }
  if (length === 0) {
    return null;
  }
  if (offset === 0 && length === viewLength) {
    return validity;
  }

  const sliced = sliceBitmap(validity, offset, length);
  return hasNullBit(sliced, length) ? sliced : null;
}

/** Validates and normalizes an explicit `Uint8Array` or `boolean[]` validity mask for `length` rows. */
export function normalizeValidity(
  validity: Uint8Array | readonly boolean[] | null | undefined,
  length: number,
): Uint8Array | null {
  if (validity === null || validity === undefined) {
    return null;
  }

  if (validity instanceof Uint8Array) {
    const minBytes = Math.ceil(length / 8);
    if (validity.byteLength < minBytes) {
      throw new ParquetError(
        "invalid-input",
        `Validity bitmap too short: expected at least ${minBytes} bytes for ${length} rows`,
      );
    }

    return validity;
  }

  if (!Array.isArray(validity)) {
    throw new ParquetError(
      "invalid-input",
      "Validity mask must be a Uint8Array bitmap or boolean[]",
    );
  }
  if (validity.length !== length) {
    throw new ParquetError(
      "invalid-input",
      `Validity mask length (${validity.length}) does not match column length (${length})`,
    );
  }

  let hasNull = false;
  for (let i = 0; i < length; i += 1) {
    if (!validity[i]) {
      hasNull = true;
      break;
    }
  }

  if (!hasNull) {
    return null;
  }

  const out = new Uint8Array((length + 7) >>> 3);
  for (let i = 0; i < length; i += 1) {
    if (validity[i]) {
      out[i >>> 3]! |= 1 << (i & 7);
    }
  }

  return out;
}

/** Allocates a packed LSB-first validity bitmap of `len` bits with bits `[0, validPrefix)` set to 1. */
export function initValidPrefixBitmap(len: number, validPrefix: number): Uint8Array {
  const bm = new Uint8Array((len + 7) >>> 3);
  const fullBytes = validPrefix >>> 3;
  bm.fill(0xff, 0, fullBytes);

  const rem = validPrefix & 7;
  if (rem !== 0) {
    bm[fullBytes] = (1 << rem) - 1;
  }

  return bm;
}

/** Builds an LSB-first validity bitmap from `null`/`undefined` entries in `values` unless `explicitValidity` is given. */
export function makeValidityBitmap(
  values: readonly unknown[],
  explicitValidity: Uint8Array | null,
): Uint8Array | null {
  if (explicitValidity !== null) {
    return explicitValidity;
  }

  const len = values.length;
  let firstNull = -1;
  for (let i = 0; i < len; i += 1) {
    const v = values[i];
    if (v === null || v === undefined) {
      firstNull = i;
      break;
    }
  }

  if (firstNull === -1) {
    return null;
  }

  const bm = initValidPrefixBitmap(len, firstNull);
  for (let i = firstNull + 1; i < len; i += 1) {
    const v = values[i];
    if (v !== null && v !== undefined) {
      bm[i >>> 3]! |= 1 << (i & 7);
    }
  }

  return bm;
}

/** Slices a byte-aligned `Uint8Array` bitmap or `boolean[]` mask to `[start, end)`. */
export function sliceValidityInput(
  validity: Uint8Array | readonly boolean[] | null | undefined,
  start: number,
  end: number,
): Uint8Array | null {
  if (validity === null || validity === undefined) {
    return null;
  }

  const len = end - start;
  if (validity instanceof Uint8Array) {
    if ((start & 7) !== 0) {
      throw new ParquetError(
        "invalid-input",
        `Sliced validity bitmap start (${start}) must be byte-aligned`,
      );
    }

    const minBytes = Math.ceil(len / 8);
    const byteStart = Math.floor(start / 8);
    const sub = validity.subarray(byteStart, byteStart + minBytes);
    if (sub.byteLength < minBytes) {
      throw new ParquetError(
        "invalid-input",
        `Validity bitmap too short: expected at least ${minBytes} bytes for ${len} rows`,
      );
    }

    return sub;
  }

  if (!Array.isArray(validity)) {
    throw new ParquetError(
      "invalid-input",
      "Validity mask must be a Uint8Array bitmap or boolean[]",
    );
  }

  return normalizeValidity(validity.slice(start, end), len);
}
