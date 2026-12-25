import {
  ParquetError,
  type DecimalMode,
  type Int64Mode,
  type TimeUnit,
  type TimestampMode,
} from "@par1/core";

const ASCII_CHUNK_BYTES = 128 * 1024;
const HAS_NODE_BUFFER = typeof Buffer !== "undefined" && typeof Buffer.from === "function";
const UTF8_DECODER = new TextDecoder("utf-8");
const LATIN1_DECODER = new TextDecoder("latin1");

const HEX_TABLE: readonly string[] = Array.from({ length: 256 }, (_, i) =>
  i.toString(16).padStart(2, "0"),
);

const POPCOUNT_TABLE = new Uint8Array(256);
for (let i = 0; i < 256; i += 1) {
  POPCOUNT_TABLE[i] = (POPCOUNT_TABLE[i >>> 1]! + (i & 1)) & 0xff;
}

/** Creates a single cached Node/Bun `Buffer` wrapper over `data`, or `null` when unavailable. */
export function createNodeBufferView(data: Uint8Array): Buffer | null {
  return HAS_NODE_BUFFER ? Buffer.from(data.buffer, data.byteOffset, data.byteLength) : null;
}

/** Returns `true` if bit `index` is valid (set to 1) in an LSB-first validity bitmap. */
export function isBitValid(validity: Uint8Array | null, index: number): boolean {
  if (validity === null) {
    return true;
  }

  const byte = validity[index >>> 3];
  return byte !== undefined && ((byte >>> (index & 7)) & 1) !== 0;
}

/** Reads bit `index` from a packed LSB-first boolean values bitmap. */
export function readPackedBool(values: Uint8Array, index: number): boolean {
  const byte = values[index >>> 3];
  return byte !== undefined && ((byte >>> (index & 7)) & 1) !== 0;
}

/** Counts zero (null) bits in the first `length` bits of an LSB-first bitmap. */
export function countNullBits(validity: Uint8Array | null, length: number): number {
  if (validity === null || length === 0) {
    return 0;
  }

  const fullBytes = length >>> 3;
  let valid = 0;
  for (let i = 0; i < fullBytes; i += 1) {
    valid += POPCOUNT_TABLE[validity[i]!]!;
  }

  const rem = length & 7;
  if (rem !== 0) {
    const mask = (1 << rem) - 1;
    valid += POPCOUNT_TABLE[validity[fullBytes]! & mask]!;
  }

  return length - valid;
}

/** Intersects two optional LSB-first validity bitmaps over `length` bits. */
export function intersectBitmaps(
  a: Uint8Array | null,
  b: Uint8Array | null,
  length: number,
): Uint8Array | null {
  if (a === null) return b;
  if (b === null) return a;
  if (length === 0) return null;

  const byteLen = (length + 7) >>> 3;
  const out = new Uint8Array(byteLen);
  for (let i = 0; i < byteLen; i += 1) {
    out[i] = (a[i] ?? 0) & (b[i] ?? 0);
  }

  return out;
}

/** Decodes an IEEE-754 binary16 bit pattern (`0..65535`) to a JS `number`. */
export function decodeFloat16(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;

  if (exp === 0) {
    if (frac === 0) {
      return sign === -1 ? -0 : 0;
    }
    return sign * (frac / 1024) * 6.103515625e-5; // 2^-14
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : Number.NaN;
  }

  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

/** Cached ES2025 `Float16Array` constructor when supported by the active JS engine. */
export const FLOAT16_ARRAY_CTOR:
  | (new (buffer: ArrayBuffer, byteOffset?: number, length?: number) => ArrayBufferView)
  | undefined = (
  globalThis as {
    readonly Float16Array?: new (
      buffer: ArrayBuffer,
      byteOffset?: number,
      length?: number,
    ) => ArrayBufferView;
  }
).Float16Array;

/** Whether the active JS engine natively supports `Float16Array`. */
export const HAS_FLOAT16_ARRAY: boolean = typeof FLOAT16_ARRAY_CTOR === "function";

/** Reads an offset entry at `index` as a JS `number`. */
export function readOffset(offsets: Int32Array | BigInt64Array, index: number): number {
  if (offsets instanceof Int32Array) {
    return offsets[index]!;
  }
  return Number(offsets[index]!);
}

/** Decodes a single UTF-8 string row at logical index `index` using a cached `Buffer` view. */
export function decodeUtf8At(
  data: Uint8Array,
  offsets: Int32Array | BigInt64Array,
  validity: Uint8Array | null,
  index: number,
  nodeBuf: Buffer | null,
): string | null {
  if (!isBitValid(validity, index)) {
    return null;
  }

  const start = offsets instanceof Int32Array ? offsets[index]! : Number(offsets[index]!);
  const end = offsets instanceof Int32Array ? offsets[index + 1]! : Number(offsets[index + 1]!);
  if (start === end) {
    return "";
  }

  if (nodeBuf !== null) {
    return nodeBuf.toString("utf8", start, end);
  }
  return UTF8_DECODER.decode(data.subarray(start, end));
}

/**
 * Decodes `[0, length)` UTF-8 rows into a JS string array using chunked ASCII
 * slicing (preventing V8 `SlicedString` retention) and zero-subarray
 * `Buffer.toString` on Node/Bun.
 */
export function decodeUtf8Array(
  data: Uint8Array,
  offsets: Int32Array | BigInt64Array,
  validity: Uint8Array | null,
  isAscii: boolean,
  length: number,
  nodeBuf: Buffer | null,
): (string | null)[] {
  const out = new Array<string | null>(length);
  if (length === 0) {
    return out;
  }

  const isI32 = offsets instanceof Int32Array;
  const i32 = isI32 ? offsets : null;
  const i64 = isI32 ? null : offsets;

  if (isAscii) {
    let i = 0;
    while (i < length) {
      const chunkByteStart = i32 !== null ? i32[i]! : Number(i64![i]!);
      let chunkEndRow = i;
      let chunkByteEnd = chunkByteStart;

      while (chunkEndRow < length) {
        const nextEnd = i32 !== null ? i32[chunkEndRow + 1]! : Number(i64![chunkEndRow + 1]!);
        if (chunkEndRow > i && nextEnd - chunkByteStart > ASCII_CHUNK_BYTES) {
          break;
        }
        chunkByteEnd = nextEnd;
        chunkEndRow += 1;
      }

      if (chunkByteEnd === chunkByteStart) {
        if (validity === null) {
          for (let r = i; r < chunkEndRow; r += 1) {
            out[r] = "";
          }
        } else {
          for (let r = i; r < chunkEndRow; r += 1) {
            out[r] = isBitValid(validity, r) ? "" : null;
          }
        }
      } else {
        const chunkStr = nodeBuf
          ? nodeBuf.toString("latin1", chunkByteStart, chunkByteEnd)
          : LATIN1_DECODER.decode(data.subarray(chunkByteStart, chunkByteEnd));

        let prev = 0;
        if (i32 !== null) {
          if (validity === null) {
            for (let r = i; r < chunkEndRow; r += 1) {
              const e = i32[r + 1]! - chunkByteStart;
              out[r] = prev === e ? "" : chunkStr.slice(prev, e);
              prev = e;
            }
          } else {
            for (let r = i; r < chunkEndRow; r += 1) {
              const e = i32[r + 1]! - chunkByteStart;
              out[r] = !isBitValid(validity, r)
                ? null
                : prev === e
                  ? ""
                  : chunkStr.slice(prev, e);
              prev = e;
            }
          }
        } else {
          for (let r = i; r < chunkEndRow; r += 1) {
            const e = Number(i64![r + 1]!) - chunkByteStart;
            out[r] = !isBitValid(validity, r)
              ? null
              : prev === e
                ? ""
                : chunkStr.slice(prev, e);
            prev = e;
          }
        }
      }

      i = chunkEndRow;
    }

    return out;
  }

  let prev = i32 !== null ? i32[0]! : Number(i64![0]!);

  if (nodeBuf !== null) {
    if (i32 !== null) {
      if (validity === null) {
        for (let r = 0; r < length; r += 1) {
          const e = i32[r + 1]!;
          out[r] = prev === e ? "" : nodeBuf.toString("utf8", prev, e);
          prev = e;
        }
      } else {
        for (let r = 0; r < length; r += 1) {
          const e = i32[r + 1]!;
          out[r] = !isBitValid(validity, r)
            ? null
            : prev === e
              ? ""
              : nodeBuf.toString("utf8", prev, e);
          prev = e;
        }
      }
    } else {
      for (let r = 0; r < length; r += 1) {
        const e = Number(i64![r + 1]!);
        out[r] = !isBitValid(validity, r)
          ? null
          : prev === e
            ? ""
            : nodeBuf.toString("utf8", prev, e);
        prev = e;
      }
    }

    return out;
  }

  for (let r = 0; r < length; r += 1) {
    const e = i32 !== null ? i32[r + 1]! : Number(i64![r + 1]!);
    out[r] = !isBitValid(validity, r)
      ? null
      : prev === e
        ? ""
        : UTF8_DECODER.decode(data.subarray(prev, e));
    prev = e;
  }

  return out;
}

/** Formats 16 raw bytes at `offset` as a canonical RFC 4122 lowercase UUID string. */
export function formatUuid(bytes: Uint8Array, offset: number): string {
  return (
    HEX_TABLE[bytes[offset]!]! +
    HEX_TABLE[bytes[offset + 1]!]! +
    HEX_TABLE[bytes[offset + 2]!]! +
    HEX_TABLE[bytes[offset + 3]!]! +
    "-" +
    HEX_TABLE[bytes[offset + 4]!]! +
    HEX_TABLE[bytes[offset + 5]!]! +
    "-" +
    HEX_TABLE[bytes[offset + 6]!]! +
    HEX_TABLE[bytes[offset + 7]!]! +
    "-" +
    HEX_TABLE[bytes[offset + 8]!]! +
    HEX_TABLE[bytes[offset + 9]!]! +
    "-" +
    HEX_TABLE[bytes[offset + 10]!]! +
    HEX_TABLE[bytes[offset + 11]!]! +
    HEX_TABLE[bytes[offset + 12]!]! +
    HEX_TABLE[bytes[offset + 13]!]! +
    HEX_TABLE[bytes[offset + 14]!]! +
    HEX_TABLE[bytes[offset + 15]!]!
  );
}

/** Converts a 64-bit signed or unsigned integer according to `mode`. */
export function convertInt64(value: bigint, mode: Int64Mode): bigint | number | string {
  switch (mode) {
    case "bigint":
      return value;
    case "number": {
      if (value < -9007199254740991n || value > 9007199254740991n) {
        throw new ParquetError(
          "invalid-input",
          `64-bit integer ${value.toString()} exceeds Number.MAX_SAFE_INTEGER; use int64: "bigint", "string", or "number-lossy"`,
        );
      }

      return Number(value);
    }
    case "number-lossy":
      return Number(value);
    case "string":
      return value.toString();
  }
}

/** Converts a raw Parquet timestamp integer (`unit`) according to `mode`. */
export function convertTimestamp(
  raw: bigint,
  unit: TimeUnit,
  mode: TimestampMode,
): bigint | number | Date {
  if (mode === "bigint") {
    return raw;
  }

  let ms: number;
  switch (unit) {
    case "second":
      ms = Number(raw) * 1000;
      break;
    case "millisecond":
      ms = Number(raw);
      break;
    case "microsecond":
      ms = Number(floorDivBigInt(raw, 1000n));
      break;
    case "nanosecond":
      ms = Number(floorDivBigInt(raw, 1_000_000n));
      break;
  }

  return mode === "date" ? new Date(ms) : ms;
}

function floorDivBigInt(a: bigint, b: bigint): bigint {
  const q = a / b;
  const r = a % b;
  return r < 0n ? q - 1n : q;
}

/** Reads a signed little-endian two's-complement integer of `byteWidth` (16 or 32) bytes. */
export function readSignedLEBigInt(bytes: Uint8Array, offset: number, byteWidth: number): bigint {
  let result = 0n;
  for (let i = byteWidth - 1; i >= 0; i -= 1) {
    result = (result << 8n) | BigInt(bytes[offset + i]!);
  }

  const signBit = 1n << BigInt(byteWidth * 8 - 1);
  if ((result & signBit) !== 0n) {
    result -= 1n << BigInt(byteWidth * 8);
  }

  return result;
}

/** Formats an unscaled signed decimal integer with `scale` into string / number / bigint. */
export function formatDecimal(
  unscaled: bigint,
  scale: number,
  mode: Exclude<DecimalMode, "raw">,
): string | number | bigint {
  if (mode === "bigint") {
    return unscaled;
  }
  if (unscaled === 0n && scale <= 0) {
    return mode === "number" ? 0 : "0";
  }

  const negative = unscaled < 0n;
  const absStr = (negative ? -unscaled : unscaled).toString();
  let formatted: string;

  if (scale === 0) {
    formatted = negative ? `-${absStr}` : absStr;
  } else if (scale > 0) {
    if (absStr.length <= scale) {
      const padded = absStr.padStart(scale + 1, "0");
      formatted = `${negative ? "-" : ""}${padded.slice(0, padded.length - scale)}.${padded.slice(padded.length - scale)}`;
    } else {
      const split = absStr.length - scale;
      formatted = `${negative ? "-" : ""}${absStr.slice(0, split)}.${absStr.slice(split)}`;
    }
  } else {
    formatted = `${negative ? "-" : ""}${absStr}${"0".repeat(-scale)}`;
  }

  return mode === "number" ? Number(formatted) : formatted;
}
