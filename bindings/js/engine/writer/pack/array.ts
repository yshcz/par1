import { ParquetError, type DataType } from "@par1/core";
import type { RawWriteColumnPayload } from "../../native/writer-types.js";
import {
  EMPTY_U8,
  I16_MAX,
  I16_MIN,
  I32_MAX,
  I32_MIN,
  I32_OFFSET_MAX,
  I8_MAX,
  I8_MIN,
  U16_MAX,
  U32_MAX,
  U8_MAX,
  checkDecimalPrecision,
  checkI64Range,
  encodeFloat16,
  intervalByteWidth,
  isUtf8Type,
  parseDecimalUnscaled,
  parseUuidInto,
  toBigIntStrict,
  toDate32Days,
  toDate64Millis,
  toTimestampBigInt,
  unwrapDictType,
  writeSignedLEBigInt,
} from "./scalar.js";
import { directTypedArrayCtor } from "./typed-array.js";
import { asByteView, isBitSet, isTypedArrayLike, makeValidityBitmap } from "./validity.js";

/** Creates a native JS-string ingestion payload without an intermediate UTF-8 copy in JS. */
export function packJsStringsPayload(
  strings: readonly unknown[],
  ty: DataType,
  validity: Uint8Array | null,
  start: number,
  length: number,
  inferNulls: boolean,
  rowOffset: number = start,
): RawWriteColumnPayload {
  return {
    kind: ty.kind === "large-utf8" ? ("jsStrings64" as const) : ("jsStrings32" as const),
    length,
    validity,
    strings,
    ...(start === 0 ? {} : { start }),
    ...(rowOffset === start ? {} : { rowOffset }),
    ...(inferNulls ? {} : { inferNulls: false }),
  };
}

function packIntArray(
  values: readonly unknown[],
  validity: Uint8Array | null,
  out: Int8Array | Uint8Array | Int16Array | Uint16Array | Int32Array | Uint32Array,
  min: number,
  max: number,
  label: string,
  rowOffset: number,
): RawWriteColumnPayload {
  const len = values.length;

  if (validity === null) {
    for (let i = 0; i < len; i += 1) {
      const v = values[i];
      if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) {
        throw new ParquetError(
          "invalid-input",
          `Expected ${label} integer in [${min}, ${max}] at row ${rowOffset + i} (got ${String(v)})`,
        );
      }
      out[i] = v;
    }
  } else {
    for (let i = 0; i < len; i += 1) {
      if (isBitSet(validity, i)) {
        const v = values[i];
        if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) {
          throw new ParquetError(
            "invalid-input",
            `Expected ${label} integer in [${min}, ${max}] at row ${rowOffset + i} (got ${String(v)})`,
          );
        }
        out[i] = v;
      }
    }
  }

  return { kind: "fixed", length: len, validity, data: asByteView(out) };
}

function packFloatArray(
  values: readonly unknown[],
  validity: Uint8Array | null,
  out: Float32Array | Float64Array,
  label: string,
  rowOffset: number,
): RawWriteColumnPayload {
  const len = values.length;

  if (validity === null) {
    for (let i = 0; i < len; i += 1) {
      const v = values[i];
      if (typeof v !== "number") {
        throw new ParquetError(
          "invalid-input",
          `Expected number for ${label} at row ${rowOffset + i} (got ${typeof v})`,
        );
      }
      out[i] = v;
    }
  } else {
    for (let i = 0; i < len; i += 1) {
      if (isBitSet(validity, i)) {
        const v = values[i];
        if (typeof v !== "number") {
          throw new ParquetError(
            "invalid-input",
            `Expected number for ${label} at row ${rowOffset + i} (got ${typeof v})`,
          );
        }
        out[i] = v;
      }
    }
  }

  return { kind: "fixed", length: len, validity, data: asByteView(out) };
}

function packBinaryArray(
  values: readonly unknown[],
  large: boolean,
  validity: Uint8Array | null,
  rowOffset: number,
): RawWriteColumnPayload {
  const len = values.length;
  const offsets = large ? new BigInt64Array(len + 1) : new Int32Array(len + 1);
  let totalBytes = 0;

  for (let i = 0; i < len; i += 1) {
    if (validity === null || isBitSet(validity, i)) {
      const v = values[i];
      if (!(v instanceof Uint8Array)) {
        throw new ParquetError("invalid-input", `Expected Uint8Array at row ${rowOffset + i}`);
      }

      totalBytes += v.byteLength;
      if (!large && totalBytes > I32_OFFSET_MAX) {
        throw new ParquetError(
          "invalid-input",
          "Binary column exceeds 32-bit offset limit (2 GiB); use largeBinary",
        );
      }
    }
  }

  const data = totalBytes === 0 ? EMPTY_U8 : new Uint8Array(totalBytes);
  let cursor = 0;

  for (let i = 0; i < len; i += 1) {
    if (validity === null || isBitSet(validity, i)) {
      const v = values[i] as Uint8Array;
      data.set(v, cursor);
      cursor += v.byteLength;
    }

    if (large) {
      (offsets as BigInt64Array)[i + 1] = BigInt(cursor);
    } else {
      (offsets as Int32Array)[i + 1] = cursor;
    }
  }

  return {
    kind: large ? "bytes64" : "bytes32",
    length: len,
    validity,
    offsets: asByteView(offsets),
    data,
    isUtf8: false,
  };
}

/** Packs a JS value array (including nested lists, structs, and maps) into a native write payload. */
export function packJsArray(
  values: readonly unknown[],
  targetType: DataType,
  explicitValidity: Uint8Array | null,
  inferNulls: boolean = explicitValidity === null,
  columnPath?: string,
  rowOffset = 0,
): RawWriteColumnPayload {
  const ty = unwrapDictType(targetType);
  const len = values.length;

  // Hand JS string arrays directly to N-API so UTF-8 encoding and null-bitmap
  // inference run in a single native pass without an intermediate JS Buffer.
  if (isUtf8Type(ty)) {
    return packJsStringsPayload(values, ty, explicitValidity, 0, len, inferNulls, rowOffset);
  }

  const validity = inferNulls ? makeValidityBitmap(values, explicitValidity) : explicitValidity;

  switch (ty.kind) {
    case "null":
      return { kind: "null", length: len, validity: null };

    case "boolean": {
      const out = new Uint8Array((len + 7) >>> 3);

      if (validity === null) {
        for (let i = 0; i < len; i += 1) {
          const v = values[i];
          if (typeof v !== "boolean") {
            throw new ParquetError("invalid-input", `Expected boolean at row ${rowOffset + i}`);
          }
          if (v) out[i >>> 3]! |= 1 << (i & 7);
        }
      } else {
        for (let i = 0; i < len; i += 1) {
          if (isBitSet(validity, i)) {
            const v = values[i];
            if (typeof v !== "boolean") {
              throw new ParquetError("invalid-input", `Expected boolean at row ${rowOffset + i}`);
            }
            if (v) out[i >>> 3]! |= 1 << (i & 7);
          }
        }
      }

      return { kind: "boolean", length: len, validity, values: out };
    }

    case "int8":
      return packIntArray(values, validity, new Int8Array(len), I8_MIN, I8_MAX, "int8", rowOffset);
    case "uint8":
      return packIntArray(values, validity, new Uint8Array(len), 0, U8_MAX, "uint8", rowOffset);
    case "int16":
      return packIntArray(values, validity, new Int16Array(len), I16_MIN, I16_MAX, "int16", rowOffset);
    case "uint16":
      return packIntArray(values, validity, new Uint16Array(len), 0, U16_MAX, "uint16", rowOffset);
    case "int32":
    case "time32":
      return packIntArray(values, validity, new Int32Array(len), I32_MIN, I32_MAX, ty.kind, rowOffset);
    case "uint32":
      return packIntArray(values, validity, new Uint32Array(len), 0, U32_MAX, "uint32", rowOffset);
    case "float32":
      return packFloatArray(values, validity, new Float32Array(len), "float32", rowOffset);
    case "float64":
      return packFloatArray(values, validity, new Float64Array(len), "float64", rowOffset);

    case "float16": {
      const out = new Uint16Array(len);

      if (validity === null) {
        for (let i = 0; i < len; i += 1) {
          const v = values[i];
          if (typeof v !== "number") {
            throw new ParquetError(
              "invalid-input",
              `Expected number for float16 at row ${rowOffset + i}`,
            );
          }
          out[i] = encodeFloat16(v);
        }
      } else {
        for (let i = 0; i < len; i += 1) {
          if (isBitSet(validity, i)) {
            const v = values[i];
            if (typeof v !== "number") {
              throw new ParquetError(
                "invalid-input",
                `Expected number for float16 at row ${rowOffset + i}`,
              );
            }
            out[i] = encodeFloat16(v);
          }
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "int64":
    case "time64":
    case "duration": {
      const out = new BigInt64Array(len);

      if (validity === null) {
        for (let i = 0; i < len; i += 1) {
          out[i] = toBigIntStrict(values[i], ty.kind, true);
        }
      } else {
        for (let i = 0; i < len; i += 1) {
          if (isBitSet(validity, i)) {
            out[i] = toBigIntStrict(values[i], ty.kind, true);
          }
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "uint64": {
      const out = new BigUint64Array(len);

      if (validity === null) {
        for (let i = 0; i < len; i += 1) {
          out[i] = toBigIntStrict(values[i], "uint64", false);
        }
      } else {
        for (let i = 0; i < len; i += 1) {
          if (isBitSet(validity, i)) {
            out[i] = toBigIntStrict(values[i], "uint64", false);
          }
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "date32": {
      const out = new Int32Array(len);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) out[i] = toDate32Days(values[i]);
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "date64": {
      const out = new BigInt64Array(len);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) out[i] = toDate64Millis(values[i]);
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "timestamp": {
      const out = new BigInt64Array(len);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          out[i] = toTimestampBigInt(values[i], ty.unit);
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "decimal32": {
      const out = new Int32Array(len);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const u = checkDecimalPrecision(
            parseDecimalUnscaled(values[i], ty.scale, columnPath),
            ty.precision,
            "decimal32",
            columnPath,
          );
          if (u < -2147483648n || u > 2147483647n) {
            const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
            throw new ParquetError("invalid-input", `${prefix}decimal32 value ${u} overflows i32`);
          }
          out[i] = Number(u);
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "decimal64": {
      const out = new BigInt64Array(len);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const u = checkDecimalPrecision(
            parseDecimalUnscaled(values[i], ty.scale, columnPath),
            ty.precision,
            "decimal64",
            columnPath,
          );
          out[i] = checkI64Range(u, "decimal64");
        }
      }

      return { kind: "fixed", length: len, validity, data: asByteView(out) };
    }

    case "decimal128":
    case "decimal256": {
      const width = ty.kind === "decimal128" ? 16 : 32;
      const out = new Uint8Array(len * width);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const v = values[i];
          if (v instanceof Uint8Array) {
            if (v.byteLength !== width) {
              const prefix = columnPath !== undefined ? `Column '${columnPath}' ` : "";
              throw new ParquetError(
                "invalid-input",
                `${prefix}${ty.kind} raw bytes must be ${width} bytes`,
              );
            }
            out.set(v, i * width);
          } else {
            const u = checkDecimalPrecision(
              parseDecimalUnscaled(v, ty.scale, columnPath),
              ty.precision,
              ty.kind,
              columnPath,
            );
            writeSignedLEBigInt(u, out, i * width, width);
          }
        }
      }

      return { kind: "fixed", length: len, validity, data: out };
    }

    case "uuid": {
      const out = new Uint8Array(len * 16);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          parseUuidInto(values[i], out, i * 16);
        }
      }

      return { kind: "fixed", length: len, validity, data: out };
    }

    case "fixed-size-binary":
    case "interval": {
      const width = ty.kind === "fixed-size-binary" ? ty.byteWidth : intervalByteWidth(ty.unit);
      const out = new Uint8Array(len * width);

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const v = values[i];
          if (!(v instanceof Uint8Array) || v.byteLength !== width) {
            throw new ParquetError(
              "invalid-input",
              `Expected ${width}-byte Uint8Array for ${ty.kind} at row ${rowOffset + i}`,
            );
          }
          out.set(v, i * width);
        }
      }

      return { kind: "fixed", length: len, validity, data: out };
    }

    case "binary":
    case "binary-view":
      return packBinaryArray(values, false, validity, rowOffset);
    case "large-binary":
      return packBinaryArray(values, true, validity, rowOffset);
    case "geometry":
    case "geography":
      return packBinaryArray(values, ty.layout === "large-binary", validity, rowOffset);

    case "fixed-size-list": {
      const size = ty.size;
      const DirectCtor = directTypedArrayCtor(unwrapDictType(ty.item.type).kind);

      if (DirectCtor !== null && size > 0 && len > 0) {
        let allTyped = true;
        for (let i = 0; i < len; i += 1) {
          if (validity === null || isBitSet(validity, i)) {
            const elem = values[i];
            if (!(elem instanceof DirectCtor)) {
              allTyped = false;
              break;
            }
            if (elem.length !== size) {
              throw new ParquetError(
                "invalid-input",
                `fixed-size-list row ${rowOffset + i} expected length ${size}, got ${elem.length}`,
              );
            }
          }
        }

        if (allTyped) {
          const out = new DirectCtor(len * size);

          for (let i = 0; i < len; i += 1) {
            if (validity === null || isBitSet(validity, i)) {
              (out as Float32Array).set(values[i] as Float32Array, i * size);
            }
          }

          return {
            kind: "fixedSizeList",
            length: len,
            validity,
            listSize: size,
            values: {
              kind: "fixed",
              length: len * size,
              validity: null,
              data: asByteView(out),
            },
          };
        }
      }

      const flat: unknown[] = new Array(len * size);

      for (let i = 0; i < len; i += 1) {
        const base = i * size;
        if (validity === null || isBitSet(validity, i)) {
          const elem = values[i];
          if (!Array.isArray(elem) && !isTypedArrayLike(elem)) {
            throw new ParquetError(
              "invalid-input",
              `Expected array or TypedArray of length ${size} for fixed-size-list at row ${rowOffset + i}`,
            );
          }

          const arrLike = elem as ArrayLike<unknown>;
          if (arrLike.length !== size) {
            throw new ParquetError(
              "invalid-input",
              `fixed-size-list row ${rowOffset + i} expected length ${size}, got ${arrLike.length}`,
            );
          }

          for (let j = 0; j < size; j += 1) {
            flat[base + j] = arrLike[j];
          }
        } else {
          for (let j = 0; j < size; j += 1) {
            flat[base + j] = null;
          }
        }
      }

      return {
        kind: "fixedSizeList",
        length: len,
        validity,
        listSize: size,
        values: packJsArray(
          flat,
          ty.item.type,
          null,
          true,
          columnPath !== undefined ? `${columnPath}.list.${ty.item.name}` : `list.${ty.item.name}`,
        ),
      };
    }

    case "list":
    case "large-list": {
      const large = ty.kind === "large-list";
      const offsets = large ? new BigInt64Array(len + 1) : new Int32Array(len + 1);
      const flat: unknown[] = [];

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const elem = values[i];
          if (!Array.isArray(elem) && !isTypedArrayLike(elem)) {
            throw new ParquetError(
              "invalid-input",
              `Expected array for ${ty.kind} at row ${rowOffset + i}`,
            );
          }

          const arrLike = elem as ArrayLike<unknown>;
          for (let j = 0; j < arrLike.length; j += 1) {
            flat.push(arrLike[j]);
          }
          if (!large && flat.length > I32_OFFSET_MAX) {
            throw new ParquetError(
              "invalid-input",
              "list column exceeds 32-bit offset limit; use largeList",
            );
          }
        }

        if (large) {
          (offsets as BigInt64Array)[i + 1] = BigInt(flat.length);
        } else {
          (offsets as Int32Array)[i + 1] = flat.length;
        }
      }

      return {
        kind: large ? "list64" : "list32",
        length: len,
        validity,
        offsets: asByteView(offsets),
        values: packJsArray(
          flat,
          ty.item.type,
          null,
          true,
          columnPath !== undefined ? `${columnPath}.list.${ty.item.name}` : `list.${ty.item.name}`,
        ),
      };
    }

    case "list-view":
    case "large-list-view": {
      const large = ty.kind === "large-list-view";
      const offsets = large ? new BigInt64Array(len) : new Int32Array(len);
      const sizes = large ? new BigInt64Array(len) : new Int32Array(len);
      const flat: unknown[] = [];

      for (let i = 0; i < len; i += 1) {
        const start = flat.length;
        if (validity === null || isBitSet(validity, i)) {
          const elem = values[i];
          if (!Array.isArray(elem) && !isTypedArrayLike(elem)) {
            throw new ParquetError(
              "invalid-input",
              `Expected array for ${ty.kind} at row ${rowOffset + i}`,
            );
          }

          const arrLike = elem as ArrayLike<unknown>;
          for (let j = 0; j < arrLike.length; j += 1) {
            flat.push(arrLike[j]);
          }
          if (!large && flat.length > I32_OFFSET_MAX) {
            throw new ParquetError(
              "invalid-input",
              "list-view column exceeds 32-bit offset limit; use large-list-view",
            );
          }
        }

        const count = flat.length - start;
        if (large) {
          (offsets as BigInt64Array)[i] = BigInt(start);
          (sizes as BigInt64Array)[i] = BigInt(count);
        } else {
          (offsets as Int32Array)[i] = start;
          (sizes as Int32Array)[i] = count;
        }
      }

      return {
        kind: large ? "listView64" : "listView32",
        length: len,
        validity,
        offsets: asByteView(offsets),
        sizes: asByteView(sizes),
        values: packJsArray(
          flat,
          ty.item.type,
          null,
          true,
          columnPath !== undefined ? `${columnPath}.list.${ty.item.name}` : `list.${ty.item.name}`,
        ),
      };
    }

    case "struct": {
      const childPayloads = ty.fields.map((childField) => {
        const childArr = new Array<unknown>(len);
        const childName = childField.name;

        for (let i = 0; i < len; i += 1) {
          if (validity === null || isBitSet(validity, i)) {
            const rec = values[i];
            if (typeof rec !== "object" || rec === null) {
              throw new ParquetError(
                "invalid-input",
                `Expected object for struct at row ${rowOffset + i}`,
              );
            }

            const obj = rec as Record<string, unknown>;
            childArr[i] = Object.hasOwn(obj, childName) ? obj[childName] : undefined;
          } else {
            childArr[i] = null;
          }
        }

        return packJsArray(
          childArr,
          childField.type,
          null,
          true,
          columnPath !== undefined ? `${columnPath}.${childName}` : childName,
          rowOffset,
        );
      });

      return {
        kind: "struct",
        length: len,
        validity,
        fields: childPayloads,
      };
    }

    case "map": {
      const offsets = new Int32Array(len + 1);
      const keysArr: unknown[] = [];
      const valsArr: unknown[] = [];

      for (let i = 0; i < len; i += 1) {
        if (validity === null || isBitSet(validity, i)) {
          const entry = values[i];
          if (entry instanceof Map) {
            for (const [k, v] of entry) {
              keysArr.push(k);
              valsArr.push(v);
            }
          } else if (Array.isArray(entry)) {
            for (const pair of entry) {
              if (!Array.isArray(pair) || pair.length !== 2) {
                throw new ParquetError(
                  "invalid-input",
                  `Map entries array at row ${rowOffset + i} must contain [key, value] tuples`,
                );
              }
              keysArr.push(pair[0]);
              valsArr.push(pair[1]);
            }
          } else if (typeof entry === "object" && entry !== null) {
            for (const [k, v] of Object.entries(entry as Record<string, unknown>)) {
              keysArr.push(k);
              valsArr.push(v);
            }
          } else {
            throw new ParquetError(
              "invalid-input",
              `Expected Map, entry tuple array, or plain object for map at row ${rowOffset + i}`,
            );
          }

          if (keysArr.length > I32_OFFSET_MAX) {
            throw new ParquetError("invalid-input", "Map column exceeds 32-bit entry offset limit");
          }
        }

        offsets[i + 1] = keysArr.length;
      }

      const entriesName = ty.entriesName ?? "entries";
      return {
        kind: "list32",
        length: len,
        validity,
        offsets: asByteView(offsets),
        keys: packJsArray(
          keysArr,
          ty.key.type,
          null,
          true,
          columnPath !== undefined
            ? `${columnPath}.${entriesName}.${ty.key.name}`
            : `${entriesName}.${ty.key.name}`,
        ),
        values: packJsArray(
          valsArr,
          ty.value.type,
          null,
          true,
          columnPath !== undefined
            ? `${columnPath}.${entriesName}.${ty.value.name}`
            : `${entriesName}.${ty.value.name}`,
        ),
      };
    }

    default:
      throw new ParquetError(
        "invalid-input",
        `Unsupported schema type ${JSON.stringify(ty.kind)} for array input`,
      );
  }
}
