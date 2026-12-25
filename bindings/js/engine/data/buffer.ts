import { ParquetError, type NumericTypedArray } from "@par1/core";
import type { RawBufRef } from "../native/reader-types.js";
import { FLOAT16_ARRAY_CTOR } from "./decode.js";

/** Defines an own enumerable property without triggering `__proto__` prototype mutation. */
export function setOwnProperty(
  target: Record<string, unknown>,
  key: string,
  value: unknown,
): void {
  if (key === "__proto__") {
    Object.defineProperty(target, key, {
      value,
      enumerable: true,
      writable: true,
      configurable: true,
    });
  } else {
    target[key] = value;
  }
}

export interface ResolvedBuf {
  readonly buffer: ArrayBuffer;
  readonly byteOffset: number;
  readonly byteLength: number;
}

export function isValidIndex(index: number, length: number): boolean {
  return Number.isInteger(index) && index >= 0 && index < length;
}

export function resolveBuf(
  ref: RawBufRef,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
): ResolvedBuf {
  if (ref.ext === -1) {
    return {
      buffer: slab,
      byteOffset: ref.byteOffset,
      byteLength: ref.byteLength,
    };
  }

  const ab = externals[ref.ext];
  if (ab === undefined) {
    throw new ParquetError("general", `Missing external buffer at index ${ref.ext}`);
  }

  return {
    buffer: ab,
    byteOffset: ref.byteOffset,
    byteLength: ref.byteLength,
  };
}

export function toUint8View(
  ref: RawBufRef,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
): Uint8Array {
  const r = resolveBuf(ref, slab, externals);
  return new Uint8Array(r.buffer, r.byteOffset, r.byteLength);
}

export function toOffsetsView(
  ref: RawBufRef,
  offsetWidth: number,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
): Int32Array | BigInt64Array {
  const r = resolveBuf(ref, slab, externals);
  if (offsetWidth === 4) {
    return new Int32Array(r.buffer, r.byteOffset, r.byteLength / 4);
  }
  return new BigInt64Array(r.buffer, r.byteOffset, r.byteLength / 8);
}

export function toTypedArray(
  typeTag: string,
  ref: RawBufRef,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
): NumericTypedArray {
  const r = resolveBuf(ref, slab, externals);

  switch (typeTag) {
    case "int8":
      return new Int8Array(r.buffer, r.byteOffset, r.byteLength);
    case "uint8":
      return new Uint8Array(r.buffer, r.byteOffset, r.byteLength);
    case "int16":
      return new Int16Array(r.buffer, r.byteOffset, r.byteLength / 2);
    case "uint16":
      return new Uint16Array(r.buffer, r.byteOffset, r.byteLength / 2);
    case "float16":
      if (FLOAT16_ARRAY_CTOR !== undefined) {
        return new FLOAT16_ARRAY_CTOR(
          r.buffer,
          r.byteOffset,
          r.byteLength / 2,
        ) as NumericTypedArray;
      }
      return new Uint16Array(r.buffer, r.byteOffset, r.byteLength / 2);
    case "int32":
    case "date32":
    case "time32":
      return new Int32Array(r.buffer, r.byteOffset, r.byteLength / 4);
    case "uint32":
      return new Uint32Array(r.buffer, r.byteOffset, r.byteLength / 4);
    case "float32":
      return new Float32Array(r.buffer, r.byteOffset, r.byteLength / 4);
    case "int64":
    case "date64":
    case "time64":
    case "timestamp":
    case "duration":
      return new BigInt64Array(r.buffer, r.byteOffset, r.byteLength / 8);
    case "uint64":
      return new BigUint64Array(r.buffer, r.byteOffset, r.byteLength / 8);
    case "float64":
      return new Float64Array(r.buffer, r.byteOffset, r.byteLength / 8);
    default:
      return new Uint8Array(r.buffer, r.byteOffset, r.byteLength);
  }
}

export function buildValidity(
  ref: RawBufRef | null,
  slab: ArrayBuffer,
  externals: readonly ArrayBuffer[],
): Uint8Array | null {
  return ref === null ? null : toUint8View(ref, slab, externals);
}
