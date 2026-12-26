import { ParquetError, type DataType, type IntervalUnit, type TimeUnit } from "@par1/core";

export const EMPTY_U8: Uint8Array = new Uint8Array(0);

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const F64_HI_IDX = IS_LITTLE_ENDIAN ? 1 : 0;
const F64_LO_IDX = IS_LITTLE_ENDIAN ? 0 : 1;
const F64_SCRATCH = new Float64Array(1);
const U32_SCRATCH = new Uint32Array(F64_SCRATCH.buffer);

export const FLOAT16_CTOR: (new (len: number) => ArrayBufferView) | undefined = (
  globalThis as { readonly Float16Array?: new (len: number) => ArrayBufferView }
).Float16Array;

export const I8_MIN = -128;
export const I8_MAX = 127;
export const U8_MAX = 255;
export const I16_MIN = -32768;
export const I16_MAX = 32767;
export const U16_MAX = 65535;
export const I32_MIN = -2147483648;
export const I32_MAX = 2147483647;
export const U32_MAX = 4294967295;
export const I32_OFFSET_MAX: number = I32_MAX;

const I64_MIN = -9223372036854775808n;
const I64_MAX = 9223372036854775807n;
const U64_MAX = 18446744073709551615n;

const DECIMAL_MAX_BY_PRECISION: readonly bigint[] = Array.from({ length: 77 }, (_, p) =>
  p === 0 ? 0n : 10n ** BigInt(p) - 1n,
);

/** Verifies that an unscaled decimal integer fits within `±(10^precision - 1)`. */
export function checkDecimalPrecision(
  val: bigint,
  precision: number,
  label: string,
  columnPath?: string,
): bigint {
  const max = DECIMAL_MAX_BY_PRECISION[precision];
  if (max === undefined || precision < 1) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError("invalid-input", `${prefix}has invalid ${label} precision ${precision}`);
  }

  if (val < -max || val > max) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError(
      "invalid-input",
      `${prefix}${label} value ${val.toString()} exceeds precision ${precision} (max ${max.toString()})`,
    );
  }

  return val;
}

function isDateValue(val: unknown): val is Date {
  return val instanceof Date || Object.prototype.toString.call(val) === "[object Date]";
}

const UUID_HYPHENATED_RE =
  /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;
const UUID_HEX32_RE = /^[0-9a-fA-F]{32}$/;
const DECIMAL_RE = /^([+-])?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/;

/** Returns the fixed byte width of a Parquet calendar `interval` unit. */
export function intervalByteWidth(unit: IntervalUnit): number {
  switch (unit) {
    case "year-month":
      return 4;
    case "day-time":
      return 8;
    case "month-day-nano":
      return 16;
  }
}

/** Strips outer `dictionary` wrappers to inspect the underlying logical value type. */
export function unwrapDictType(ty: DataType): DataType {
  let cur = ty;
  while (cur.kind === "dictionary") {
    cur = cur.value;
  }
  return cur;
}

/** Returns `true` for UTF-8 string logical types (`utf8`, `utf8-view`, `large-utf8`). */
export function isUtf8Type(ty: DataType): boolean {
  return ty.kind === "utf8" || ty.kind === "utf8-view" || ty.kind === "large-utf8";
}

/**
 * Encodes a JS `number` (IEEE-754 binary64) directly into IEEE-754 binary16
 * bits with exact round-to-nearest-even semantics and no intermediate float32
 * double-rounding.
 */
export function encodeFloat16(value: number): number {
  F64_SCRATCH[0] = value;
  const hi = U32_SCRATCH[F64_HI_IDX]!;
  const lo = U32_SCRATCH[F64_LO_IDX]!;
  const sign = (hi >>> 16) & 0x8000;
  const exp = (hi >>> 20) & 0x7ff;
  const fracHi = hi & 0x000fffff;
  const fracLo = lo;

  if (exp === 0x7ff) {
    // Infinity or NaN (preserve quiet NaN payload top bits).
    return fracHi === 0 && fracLo === 0 ? sign | 0x7c00 : sign | 0x7e00 | (fracHi >>> 10);
  }

  const unbiased = exp - 1023;
  if (unbiased > 15) {
    return sign | 0x7c00;
  }
  if (unbiased < -25) {
    return sign;
  }
  if (unbiased === -25) {
    // Exact halfway 2^-25 rounds to even (0); anything strictly larger rounds to 2^-24 (0x0001).
    return fracHi !== 0 || fracLo !== 0 ? sign | 1 : sign;
  }

  if (unbiased < -14) {
    // Subnormal binary16: unbiased in [-24, -15], totalShift in [11, 20].
    const mantHi = fracHi | 0x00100000;
    const totalShift = -4 - unbiased; // 10 + (-14 - unbiased)
    const halfFrac = mantHi >>> totalShift;
    const remHi = mantHi & ((1 << totalShift) - 1);
    const halfBit = 1 << (totalShift - 1);
    const roundUp =
      remHi > halfBit || (remHi === halfBit && (fracLo !== 0 || (halfFrac & 1) !== 0));
    return sign | (halfFrac + (roundUp ? 1 : 0));
  }

  // Normal binary16: unbiased in [-14, 15]. Carry out of 0x7bff yields 0x7c00 (+Inf).
  const halfExp = (unbiased + 15) << 10;
  const halfFrac = fracHi >>> 10;
  const remHi = fracHi & 0x3ff;
  const roundUp = remHi > 0x200 || (remHi === 0x200 && (fracLo !== 0 || (halfFrac & 1) !== 0));
  return sign | (halfExp + halfFrac + (roundUp ? 1 : 0));
}

/** Parses a UUID string or 16-byte `Uint8Array` into `out` starting at `byteOffset`. */
export function parseUuidInto(val: unknown, out: Uint8Array, byteOffset: number): void {
  if (val instanceof Uint8Array) {
    if (val.byteLength !== 16) {
      throw new ParquetError(
        "invalid-input",
        `UUID Uint8Array must be 16 bytes (got ${val.byteLength})`,
      );
    }
    out.set(val, byteOffset);
    return;
  }

  if (typeof val !== "string") {
    throw new ParquetError("invalid-input", "UUID value must be a string or 16-byte Uint8Array");
  }

  let hex: string;
  if (val.length === 36) {
    if (!UUID_HYPHENATED_RE.test(val)) {
      throw new ParquetError("invalid-input", `Invalid UUID string ${JSON.stringify(val)}`);
    }
    hex = val.replaceAll("-", "");
  } else if (val.length === 32 && UUID_HEX32_RE.test(val)) {
    hex = val;
  } else {
    throw new ParquetError("invalid-input", `Invalid UUID string ${JSON.stringify(val)}`);
  }

  for (let i = 0; i < 16; i += 1) {
    out[byteOffset + i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
}

/**
 * Parses a decimal input (`bigint` unscaled, finite `number`, or decimal /
 * scientific-notation string) into an exact unscaled `bigint` at `scale`.
 */
export function parseDecimalUnscaled(val: unknown, scale: number, columnPath?: string): bigint {
  if (typeof val === "bigint") {
    return val;
  }

  let text: string;
  if (typeof val === "number") {
    if (!Number.isFinite(val)) {
      const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
      throw new ParquetError("invalid-input", `${prefix}Decimal number must be finite (got ${val})`);
    }
    text = val.toString();
  } else if (typeof val === "string") {
    text = val.trim();
  } else {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError("invalid-input", `${prefix}Unsupported decimal value: ${String(val)}`);
  }

  const match = DECIMAL_RE.exec(text);
  if (match === null) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError("invalid-input", `${prefix}Invalid decimal value ${JSON.stringify(val)}`);
  }

  const negative = match[1] === "-";
  const intPart = match[2] ?? "";
  const fracPart = match[3] ?? match[4] ?? "";
  const exp = match[5] !== undefined ? Number.parseInt(match[5], 10) : 0;
  if (!Number.isSafeInteger(exp)) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError(
      "invalid-input",
      `${prefix}Decimal exponent out of range: ${JSON.stringify(val)}`,
    );
  }

  const rawDigits = intPart + fracPart;
  const firstNonZero = rawDigits.search(/[1-9]/);
  if (firstNonZero === -1) {
    return 0n;
  }

  let end = rawDigits.length;
  while (end > firstNonZero && rawDigits.charCodeAt(end - 1) === 48) {
    end -= 1;
  }

  const trailingZeros = rawDigits.length - end;
  const trimmed = rawDigits.slice(firstNonZero, end);
  const shift = exp - fracPart.length + trailingZeros + scale;

  if (shift < 0) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError(
      "invalid-input",
      `${prefix}Decimal value ${JSON.stringify(val)} cannot be represented exactly at scale ${scale}`,
    );
  }
  if (trimmed.length + shift > 120) {
    const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
    throw new ParquetError(
      "invalid-input",
      `${prefix}Decimal value ${JSON.stringify(val)} overflows maximum supported decimal precision`,
    );
  }

  const abs = BigInt(shift === 0 ? trimmed : trimmed + "0".repeat(shift));
  return negative ? -abs : abs;
}

/** Writes a signed two's-complement little-endian integer of `byteWidth` bytes into `out`. */
export function writeSignedLEBigInt(
  val: bigint,
  out: Uint8Array,
  offset: number,
  byteWidth: number,
): void {
  const bits = BigInt(byteWidth * 8);
  const min = -(1n << (bits - 1n));
  const max = (1n << (bits - 1n)) - 1n;
  if (val < min || val > max) {
    throw new ParquetError(
      "invalid-input",
      `Decimal integer ${val.toString()} overflows signed ${byteWidth * 8}-bit representation`,
    );
  }

  let cur = val < 0n ? (1n << bits) + val : val;
  for (let i = 0; i < byteWidth; i += 1) {
    out[offset + i] = Number(cur & 0xffn);
    cur >>= 8n;
  }
}

/** Verifies `v` fits in signed 64-bit two's-complement range. */
export function checkI64Range(v: bigint, label: string): bigint {
  if (v < I64_MIN || v > I64_MAX) {
    throw new ParquetError(
      "invalid-input",
      `${label} value ${v.toString()} overflows signed 64-bit integer`,
    );
  }

  return v;
}

function scaleMillisToTimeUnit(msInt: bigint, unit: TimeUnit): bigint {
  let scaled: bigint;
  switch (unit) {
    case "second":
      scaled = msInt >= 0n ? msInt / 1000n : (msInt - 999n) / 1000n;
      break;
    case "millisecond":
      scaled = msInt;
      break;
    case "microsecond":
      scaled = msInt * 1000n;
      break;
    case "nanosecond":
      scaled = msInt * 1_000_000n;
      break;
  }

  return checkI64Range(scaled, `timestamp(${unit})`);
}

/**
 * Converts a `bigint` (raw `unit` count), safe integer `number` (Unix
 * milliseconds), or `Date` into a signed 64-bit timestamp count in `unit`.
 */
export function toTimestampBigInt(val: unknown, unit: TimeUnit): bigint {
  if (typeof val === "bigint") {
    return checkI64Range(val, "timestamp");
  }

  if (typeof val === "number") {
    if (!Number.isSafeInteger(val)) {
      throw new ParquetError(
        "invalid-input",
        `Timestamp number must be a safe integer of Unix milliseconds (got ${val}); pass a bigint for raw ${unit} counts`,
      );
    }
    return scaleMillisToTimeUnit(BigInt(val), unit);
  }

  if (isDateValue(val)) {
    const ms = val.getTime();
    if (!Number.isFinite(ms)) {
      throw new ParquetError("invalid-input", "Invalid Date (NaN) in timestamp column");
    }
    return scaleMillisToTimeUnit(BigInt(Math.trunc(ms)), unit);
  }

  throw new ParquetError("invalid-input", `Unsupported timestamp value: ${String(val)}`);
}

/** Converts a 32-bit integer day count or `Date` into `date32` days since Unix epoch. */
export function toDate32Days(val: unknown): number {
  if (typeof val === "number") {
    if (!Number.isInteger(val) || val < I32_MIN || val > I32_MAX) {
      throw new ParquetError(
        "invalid-input",
        `Date32 number must be a 32-bit integer (got ${val})`,
      );
    }
    return val;
  }

  if (isDateValue(val)) {
    const ms = val.getTime();
    if (!Number.isFinite(ms)) {
      throw new ParquetError("invalid-input", "Invalid Date (NaN) in date32 column");
    }

    const days = Math.floor(ms / 86_400_000);
    if (days < I32_MIN || days > I32_MAX) {
      throw new ParquetError("invalid-input", `Date32 value overflows 32-bit integer (${days})`);
    }
    return days;
  }

  throw new ParquetError("invalid-input", `Unsupported date32 value: ${String(val)}`);
}

/** Converts a `bigint`, safe integer `number`, or `Date` into `date64` milliseconds since Unix epoch. */
export function toDate64Millis(val: unknown): bigint {
  if (typeof val === "bigint") {
    return checkI64Range(val, "date64");
  }

  if (typeof val === "number") {
    if (!Number.isSafeInteger(val)) {
      throw new ParquetError(
        "invalid-input",
        `Date64 number must be a safe integer (got ${val}); pass a bigint for full 64-bit range`,
      );
    }
    return BigInt(val);
  }

  if (isDateValue(val)) {
    const ms = val.getTime();
    if (!Number.isFinite(ms)) {
      throw new ParquetError("invalid-input", "Invalid Date (NaN) in date64 column");
    }
    return checkI64Range(BigInt(Math.trunc(ms)), "date64");
  }

  throw new ParquetError("invalid-input", `Unsupported date64 value: ${String(val)}`);
}

/** Converts a `bigint` or safe integer `number` into a range-checked signed or unsigned 64-bit `bigint`. */
export function toBigIntStrict(val: unknown, label: string, signed: boolean): bigint {
  let out: bigint;
  if (typeof val === "bigint") {
    out = val;
  } else if (typeof val === "number") {
    if (!Number.isSafeInteger(val)) {
      throw new ParquetError(
        "invalid-input",
        `${label} number value must be a safe integer (got ${val}); pass a bigint for 64-bit precision`,
      );
    }
    out = BigInt(val);
  } else {
    throw new ParquetError("invalid-input", `Expected bigint or safe integer for ${label}`);
  }

  if (signed) {
    return checkI64Range(out, label);
  }
  if (out < 0n || out > U64_MAX) {
    throw new ParquetError(
      "invalid-input",
      `${label} value ${out.toString()} overflows unsigned 64-bit integer`,
    );
  }

  return out;
}
