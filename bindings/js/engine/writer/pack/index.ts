import { ParquetError, type ColumnBatch, type Field, type Schema } from "@par1/core";
import {
  UNBRANDED_BATCH_MSG,
  isColumnBatchLike,
  isUnbrandedBatchLike,
} from "@par1/core/internal";
import type { RawWriteColumnPayload } from "../../native/writer-types.js";
import { packJsArray, packJsStringsPayload } from "./array.js";
import {
  I32_MAX,
  I32_MIN,
  isUtf8Type,
  toBigIntStrict,
  toTimestampBigInt,
  unwrapDictType,
} from "./scalar.js";
import {
  fixedTypedStride,
  isZeroWidthTypedInput,
  packTypedArrayDirect,
  sliceTypedArray,
} from "./typed-array.js";
import {
  asByteView,
  initValidPrefixBitmap,
  isColumnView,
  isNullableColumnInput,
  isTypedArrayLike,
  normalizeValidity,
  sliceValidityInput,
} from "./validity.js";
import { packColumnView } from "./view.js";

/** Packed columnar payloads ready for native `writeColumns*` calls. */
export interface PackedColumns {
  readonly numRows: number;
  readonly columns: RawWriteColumnPayload[];
}

function rethrowWithColumnName(columnName: string, err: unknown): never {
  if (
    err instanceof ParquetError &&
    err.code === "invalid-input" &&
    !err.message.startsWith("Column '")
  ) {
    throw new ParquetError("invalid-input", `Column '${columnName}': ${err.message}`, {
      cause: err.cause,
    });
  }

  throw err;
}

function packColumnInternal(
  field: Field,
  input: unknown,
  start: number | undefined,
  end: number | undefined,
  expectedRows?: number,
): RawWriteColumnPayload {
  const slicing = start !== undefined && end !== undefined;
  const sliceLen = slicing ? end - start : expectedRows;

  try {
    if (isColumnView(input)) {
      return slicing
        ? packColumnView(input, field.type, start, end - start)
        : packColumnView(input, field.type);
    }

    let rawValues: unknown = input;
    let rawValidity: Uint8Array | readonly boolean[] | null | undefined = null;

    if (isNullableColumnInput(input)) {
      rawValues = input.values;
      rawValidity = input.validity;
    }

    if (isTypedArrayLike(rawValues)) {
      const typed = slicing ? sliceTypedArray(rawValues, field.type, start, end) : rawValues;
      const prelim = packTypedArrayDirect(typed, field.type, null, sliceLen);
      const validity = slicing
        ? sliceValidityInput(rawValidity, start, end)
        : normalizeValidity(rawValidity, prelim.length);

      return validity === null ? prelim : { ...prelim, validity };
    }

    if (Array.isArray(rawValues)) {
      const ty = unwrapDictType(field.type);
      const hasExplicitValidity = rawValidity !== null && rawValidity !== undefined;
      const validity = slicing
        ? sliceValidityInput(rawValidity, start, end)
        : normalizeValidity(rawValidity, rawValues.length);

      if (isUtf8Type(ty)) {
        const s = slicing ? start : 0;
        const len = slicing ? end - start : rawValues.length;
        return packJsStringsPayload(rawValues, ty, validity, s, len, !hasExplicitValidity, s);
      }

      const arr = slicing ? rawValues.slice(start, end) : rawValues;
      return packJsArray(
        arr,
        field.type,
        validity,
        !hasExplicitValidity,
        field.name,
        slicing ? start : 0,
      );
    }
  } catch (err) {
    rethrowWithColumnName(field.name, err);
  }

  throw new ParquetError(
    "invalid-input",
    `Unsupported column input for field ${JSON.stringify(field.name)} (expected Array, TypedArray, ColumnView, or { values, validity })`,
  );
}

function packColumn(
  field: Field,
  input: unknown,
  expectedRows?: number,
): RawWriteColumnPayload {
  return packColumnInternal(field, input, undefined, undefined, expectedRows);
}

function inferColumnInputLength(field: Field, input: unknown): number | null {
  if (isColumnView(input)) {
    return Number.isSafeInteger(input.length) && input.length >= 0 ? input.length : null;
  }

  if (isTypedArrayLike(input)) {
    const stride = fixedTypedStride(field.type);
    if (stride === null || stride === 0) {
      return null;
    }

    const viewLen = (input as unknown as ArrayLike<unknown>).length;
    if (viewLen % stride !== 0) {
      return null; // Let packTypedArrayDirect raise the exact detailed error.
    }
    return viewLen / stride;
  }

  if (isNullableColumnInput(input)) {
    return inferColumnInputLength(field, input.values);
  }
  if (Array.isArray(input)) {
    return input.length;
  }
  return null;
}

function isValidityConsistentForLength(
  validity: Uint8Array | readonly boolean[] | null | undefined,
  numRows: number,
): boolean {
  if (validity === null || validity === undefined) {
    return true;
  }
  if (validity instanceof Uint8Array) {
    return validity.byteLength >= ((numRows + 7) >>> 3);
  }
  return Array.isArray(validity) && validity.length === numRows;
}

/**
 * Inspects a columnar batch map and returns its uniform row count when all
 * columns and explicit validity masks are valid and consistent, or `null` if
 * the batch should fall back to single-shot validation in {@link packColumnsMap}.
 */
export function inspectColumnsBatchLength(
  schema: Schema,
  columns: Readonly<Record<string, unknown>>,
): number | null {
  const fields = schema.fields;
  if (fields.length === 0) {
    return 0;
  }

  let numRows: number | undefined;
  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i]!;
    if (!Object.hasOwn(columns, field.name)) {
      return null;
    }

    const input = columns[field.name];
    if (isZeroWidthTypedInput(field, input)) {
      continue;
    }

    const len = inferColumnInputLength(field, input);
    if (len === null) {
      return null;
    }
    if (numRows === undefined) {
      numRows = len;
    } else if (len !== numRows) {
      return null;
    }
  }

  if (numRows === undefined) {
    return null;
  }

  // Validate every NullableColumnInput validity mask upfront so mismatched or
  // malformed masks fail before chunk 0 is ever written.
  for (let i = 0; i < fields.length; i += 1) {
    const input = columns[fields[i]!.name];
    if (isNullableColumnInput(input) && !isValidityConsistentForLength(input.validity, numRows)) {
      return null;
    }
  }

  return numRows;
}

/**
 * Packs a byte-aligned row slice `[start, end)` (`start % 8 === 0`) of a
 * columnar batch map without copying backing TypedArrays, validity bitmaps,
 * or JS string arrays.
 */
export function packColumnsMapSlice(
  schema: Schema,
  columns: Readonly<Record<string, unknown>>,
  start: number,
  end: number,
): PackedColumns {
  const fields = schema.fields;
  const packed: RawWriteColumnPayload[] = new Array(fields.length);

  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i]!;
    packed[i] = packColumnInternal(field, columns[field.name], start, end);
  }

  return { numRows: end - start, columns: packed };
}

/** Packs a map of column names to columnar inputs in `schema` order. */
export function packColumnsMap(
  schema: Schema,
  columns: Readonly<Record<string, unknown>>,
): PackedColumns {
  const fields = schema.fields;
  if (fields.length === 0) {
    return { numRows: 0, columns: [] };
  }

  const packed: RawWriteColumnPayload[] = new Array(fields.length);
  // A zero-width value occupies no bytes at any row count. Pack those
  // inputs last so another column can establish the batch length.
  const deferred: number[] = [];
  let numRows: number | undefined;

  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i]!;
    if (!Object.hasOwn(columns, field.name)) {
      throw new ParquetError(
        "invalid-input",
        `Missing column ${JSON.stringify(field.name)} in writeColumns() input`,
      );
    }

    const input = columns[field.name];
    if (numRows === undefined && isZeroWidthTypedInput(field, input)) {
      deferred.push(i);
      continue;
    }

    const payload = packColumn(field, input, numRows);
    if (numRows === undefined) {
      numRows = payload.length;
    } else if (payload.length !== numRows) {
      throw new ParquetError(
        "invalid-input",
        `Column ${JSON.stringify(field.name)} length (${payload.length}) does not match batch row count (${numRows})`,
      );
    }

    packed[i] = payload;
  }

  for (let d = 0; d < deferred.length; d += 1) {
    const i = deferred[d]!;
    const field = fields[i]!;
    const payload = packColumn(field, columns[field.name], numRows);
    if (numRows === undefined) {
      numRows = payload.length;
    } else if (payload.length !== numRows) {
      throw new ParquetError(
        "invalid-input",
        `Column ${JSON.stringify(field.name)} length (${payload.length}) does not match batch row count (${numRows})`,
      );
    }

    packed[i] = payload;
  }

  return { numRows: numRows ?? 0, columns: packed };
}

/**
 * Packs a reader {@link ColumnBatch} directly in `schema` order without
 * JS-side re-materialization.
 */
export function packColumnBatch(schema: Schema, batch: ColumnBatch): PackedColumns {
  const fields = schema.fields;
  const packed: RawWriteColumnPayload[] = new Array(fields.length);

  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i]!;
    const view = batch.column(field.name);
    try {
      packed[i] = packColumnView(view, field.type);
    } catch (err) {
      rethrowWithColumnName(field.name, err);
    }
  }

  return { numRows: batch.numRows, columns: packed };
}

function extractRowField(
  rows: readonly Record<string, unknown>[],
  start: number,
  numRows: number,
  name: string,
  checkOwn: boolean,
  out: unknown[],
): void {
  if (checkOwn) {
    for (let i = 0; i < numRows; i += 1) {
      const row = rows[start + i]!;
      out[i] = Object.hasOwn(row, name) ? row[name] : undefined;
    }
  } else {
    for (let i = 0; i < numRows; i += 1) {
      out[i] = rows[start + i]![name];
    }
  }
}

function packRowsBigIntDirect(
  rows: readonly Record<string, unknown>[],
  start: number,
  numRows: number,
  name: string,
  label: string,
  signed: boolean,
): RawWriteColumnPayload {
  const out = signed ? new BigInt64Array(numRows) : new BigUint64Array(numRows);
  let validity: Uint8Array | null = null;

  for (let i = 0; i < numRows; i += 1) {
    const v = rows[start + i]![name];
    if (v === null || v === undefined) {
      if (validity === null) validity = initValidPrefixBitmap(numRows, i);
    } else {
      if (validity !== null) validity[i >>> 3]! |= 1 << (i & 7);
      out[i] = toBigIntStrict(v, label, signed);
    }
  }

  return { kind: "fixed", length: numRows, validity, data: asByteView(out) };
}

/**
 * Transposes `rows[start..end)` into packed columnar payloads one column at a
 * time, using direct single-pass loops for common scalar and UTF-8 types on
 * plain objects to avoid temporary boxed JS arrays and intermediate slices.
 */
export function packRowsRange(
  schema: Schema,
  rows: readonly Record<string, unknown>[],
  start = 0,
  end: number = rows.length,
  rowBase: number = start,
): PackedColumns {
  const numRows = end - start;
  let allPlain = true;

  for (let i = 0; i < numRows; i += 1) {
    const row = rows[start + i];
    if (typeof row !== "object" || row === null) {
      throw new ParquetError("invalid-input", `Row ${rowBase + i} must be an object`);
    }
    if (isColumnBatchLike(row)) {
      throw new ParquetError(
        "invalid-input",
        "Expected a row object in writeRows(), got a ColumnBatch; use writeBatch() or pass batches to writeParquet()",
      );
    }
    if (isUnbrandedBatchLike(row)) {
      throw new ParquetError("invalid-input", UNBRANDED_BATCH_MSG);
    }

    if (allPlain) {
      const proto: unknown = Object.getPrototypeOf(row);
      if (proto !== Object.prototype && proto !== null) {
        allPlain = false;
      }
    }
  }

  const fields = schema.fields;
  const packed: RawWriteColumnPayload[] = new Array(fields.length);
  let scratchCol: unknown[] | null = null;

  for (let c = 0; c < fields.length; c += 1) {
    const field = fields[c]!;
    const name = field.name;
    const checkOwn = !allPlain || name in Object.prototype;
    const ty = unwrapDictType(field.type);

    try {
      // UTF-8 strings cannot reuse `scratchCol` because `jsStrings*` retains the
      // array until native `shred_js_columns` reads all columns after packing.
      if (isUtf8Type(ty)) {
        const strings = new Array<unknown>(numRows);
        extractRowField(rows, start, numRows, name, checkOwn, strings);
        packed[c] = packJsStringsPayload(strings, ty, null, 0, numRows, true, rowBase);
        continue;
      }

      if (!checkOwn) {
        switch (ty.kind) {
          case "int64":
          case "time64":
          case "duration":
            packed[c] = packRowsBigIntDirect(rows, start, numRows, name, ty.kind, true);
            continue;

          case "uint64":
            packed[c] = packRowsBigIntDirect(rows, start, numRows, name, "uint64", false);
            continue;

          case "timestamp": {
            const out = new BigInt64Array(numRows);
            let validity: Uint8Array | null = null;
            const unit = ty.unit;

            for (let i = 0; i < numRows; i += 1) {
              const v = rows[start + i]![name];
              if (v === null || v === undefined) {
                if (validity === null) validity = initValidPrefixBitmap(numRows, i);
              } else {
                if (validity !== null) validity[i >>> 3]! |= 1 << (i & 7);
                out[i] = toTimestampBigInt(v, unit);
              }
            }

            packed[c] = { kind: "fixed", length: numRows, validity, data: asByteView(out) };
            continue;
          }

          case "float64":
          case "float32": {
            const out =
              ty.kind === "float64" ? new Float64Array(numRows) : new Float32Array(numRows);
            let validity: Uint8Array | null = null;

            for (let i = 0; i < numRows; i += 1) {
              const v = rows[start + i]![name];
              if (v === null || v === undefined) {
                if (validity === null) validity = initValidPrefixBitmap(numRows, i);
              } else {
                if (typeof v !== "number") {
                  throw new ParquetError(
                    "invalid-input",
                    `Expected number for ${ty.kind} at row ${rowBase + i} (got ${typeof v})`,
                  );
                }

                if (validity !== null) validity[i >>> 3]! |= 1 << (i & 7);
                out[i] = v;
              }
            }

            packed[c] = { kind: "fixed", length: numRows, validity, data: asByteView(out) };
            continue;
          }

          case "int32":
          case "time32": {
            const out = new Int32Array(numRows);
            let validity: Uint8Array | null = null;

            for (let i = 0; i < numRows; i += 1) {
              const v = rows[start + i]![name];
              if (v === null || v === undefined) {
                if (validity === null) validity = initValidPrefixBitmap(numRows, i);
              } else {
                if (typeof v !== "number" || !Number.isInteger(v) || v < I32_MIN || v > I32_MAX) {
                  throw new ParquetError(
                    "invalid-input",
                    `Expected ${ty.kind} integer in [${I32_MIN}, ${I32_MAX}] at row ${rowBase + i} (got ${String(v)})`,
                  );
                }

                if (validity !== null) validity[i >>> 3]! |= 1 << (i & 7);
                out[i] = v;
              }
            }

            packed[c] = { kind: "fixed", length: numRows, validity, data: asByteView(out) };
            continue;
          }

          case "boolean": {
            const out = new Uint8Array((numRows + 7) >>> 3);
            let validity: Uint8Array | null = null;

            for (let i = 0; i < numRows; i += 1) {
              const v = rows[start + i]![name];
              if (v === null || v === undefined) {
                if (validity === null) validity = initValidPrefixBitmap(numRows, i);
              } else {
                if (typeof v !== "boolean") {
                  throw new ParquetError("invalid-input", `Expected boolean at row ${rowBase + i}`);
                }

                if (validity !== null) validity[i >>> 3]! |= 1 << (i & 7);
                if (v) out[i >>> 3]! |= 1 << (i & 7);
              }
            }

            packed[c] = { kind: "boolean", length: numRows, validity, values: out };
            continue;
          }
        }
      }

      if (scratchCol === null) {
        scratchCol = new Array<unknown>(numRows);
      }

      extractRowField(rows, start, numRows, name, checkOwn, scratchCol);
      packed[c] = packJsArray(scratchCol, field.type, null, true, name, rowBase);
    } catch (err) {
      rethrowWithColumnName(name, err);
    }
  }

  return { numRows, columns: packed };
}
