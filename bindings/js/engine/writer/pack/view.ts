import { ParquetError, type ColumnView, type DataType } from "@par1/core";
import { BINARY_SOURCE_TYPE_SYMBOL, sliceBitmap } from "@par1/core/internal";
import type { RawWriteColumnPayload } from "../../native/writer-types.js";
import {
  EMPTY_U8,
  I32_OFFSET_MAX,
  intervalByteWidth,
  isUtf8Type,
  unwrapDictType,
} from "./scalar.js";
import { asByteView, sliceViewValidity } from "./validity.js";

function rebaseOffsets(
  offsets: Int32Array | BigInt64Array,
  length: number,
  first: number,
): Int32Array | BigInt64Array {
  if (offsets instanceof BigInt64Array) {
    const out = new BigInt64Array(length + 1);
    const base = BigInt(first);
    for (let i = 0; i <= length; i += 1) {
      out[i] = offsets[i]! - base;
    }
    return out;
  }

  const out = new Int32Array(length + 1);
  for (let i = 0; i <= length; i += 1) {
    out[i] = offsets[i]! - first;
  }
  return out;
}

function compactBytesView(
  offsets: Int32Array | BigInt64Array,
  data: Uint8Array,
  length: number,
): { readonly offsets: Int32Array | BigInt64Array; readonly data: Uint8Array } {
  const is64 = offsets instanceof BigInt64Array;
  if (length === 0) {
    return {
      offsets: is64 ? new BigInt64Array(1) : new Int32Array(1),
      data: EMPTY_U8,
    };
  }

  const first = Number(offsets[0]!);
  const last = Number(offsets[length]!);
  if (offsets.length < length + 1 || !(first >= 0 && last >= first && last <= data.byteLength)) {
    throw new ParquetError(
      "invalid-input",
      `Invalid byte-array ColumnView offsets [${first}, ${last}] for buffer of ${data.byteLength} bytes`,
    );
  }

  if (first === 0) {
    return {
      offsets: offsets.length === length + 1 ? offsets : offsets.subarray(0, length + 1),
      data: last === data.byteLength ? data : data.subarray(0, last),
    };
  }

  return {
    offsets: rebaseOffsets(offsets, length, first),
    data: data.subarray(first, last),
  };
}

function validateDecimalViewTarget(
  view: Extract<ColumnView, { kind: "decimal" }>,
  target: DataType,
): void {
  const expectedWidth =
    target.kind === "decimal32"
      ? 4
      : target.kind === "decimal64"
        ? 8
        : target.kind === "decimal128"
          ? 16
          : target.kind === "decimal256"
            ? 32
            : 0;

  if (
    expectedWidth === 0 ||
    view.byteWidth !== expectedWidth ||
    view.precision !== (target as { precision: number }).precision ||
    view.scale !== (target as { scale: number }).scale
  ) {
    throw new ParquetError(
      "invalid-input",
      `Decimal ColumnView (width=${view.byteWidth}, precision=${view.precision}, scale=${view.scale}) does not match schema type ${JSON.stringify(target)}`,
    );
  }
}

/**
 * Packs a row range directly from a reader {@link ColumnView}. A sliced view
 * can retain offsets into a larger buffer. Rebasing those offsets here lets
 * the writer accept just the selected data without constructing another
 * view or materializing individual rows.
 */
export function packColumnView(
  view: ColumnView,
  targetType: DataType,
  offset = 0,
  length: number = view.length - offset,
): RawWriteColumnPayload {
  if (!Number.isSafeInteger(view.length) || view.length < 0) {
    throw new ParquetError(
      "invalid-input",
      `ColumnView length must be a non-negative safe integer (got ${view.length})`,
    );
  }

  if (
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isSafeInteger(length) ||
    length < 0 ||
    length > view.length - offset
  ) {
    throw new ParquetError(
      "invalid-input",
      `ColumnView slice range [${offset}, ${offset + length}) out of bounds for length ${view.length}`,
    );
  }

  const isFullWindow = offset === 0 && length === view.length;
  const effectiveTarget = view.kind === "dictionary" ? targetType : unwrapDictType(targetType);
  const validity = sliceViewValidity(view.validity, offset, length, view.length);

  switch (view.kind) {
    case "null":
      if (effectiveTarget.kind !== "null") {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass null ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      return { kind: "null", length, validity: null };

    case "boolean":
      if (effectiveTarget.kind !== "boolean") {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass boolean ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      return {
        kind: "boolean",
        length,
        validity,
        values: isFullWindow ? view.values : sliceBitmap(view.values, offset, length),
      };

    case "primitive": {
      if (effectiveTarget.kind !== view.type) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass ${view.type} ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      if (
        effectiveTarget.kind === "timestamp" ||
        effectiveTarget.kind === "time32" ||
        effectiveTarget.kind === "time64" ||
        effectiveTarget.kind === "duration" ||
        effectiveTarget.kind === "interval"
      ) {
        if (effectiveTarget.unit !== view.unit) {
          throw new ParquetError(
            "invalid-input",
            `ColumnView unit ${JSON.stringify(view.unit)} does not match schema ${effectiveTarget.kind} unit ${JSON.stringify(effectiveTarget.unit)}`,
          );
        }
        if (
          effectiveTarget.kind === "timestamp" &&
          (effectiveTarget.timezone ?? null) !== (view.timezone ?? null)
        ) {
          throw new ParquetError(
            "invalid-input",
            `Timestamp ColumnView timezone ${JSON.stringify(view.timezone ?? null)} does not match schema timezone ${JSON.stringify(effectiveTarget.timezone ?? null)}`,
          );
        }
      }

      let data: Uint8Array;
      if (isFullWindow) {
        data = asByteView(view.values);
      } else if (effectiveTarget.kind === "interval") {
        const width = intervalByteWidth(effectiveTarget.unit);
        data = (view.values as Uint8Array).subarray(offset * width, (offset + length) * width);
      } else {
        data = asByteView(view.values.subarray(offset, offset + length));
      }

      return { kind: "fixed", length, validity, data };
    }

    case "fixedSizeBinary":
      if (
        effectiveTarget.kind !== "fixed-size-binary" ||
        effectiveTarget.byteWidth !== view.byteWidth
      ) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass fixedSizeBinary(${view.byteWidth}) ColumnView to schema type ${JSON.stringify(effectiveTarget)}`,
        );
      }

      return {
        kind: "fixed",
        length,
        validity,
        data: isFullWindow
          ? view.data
          : view.data.subarray(offset * view.byteWidth, (offset + length) * view.byteWidth),
      };

    case "uuid":
      if (effectiveTarget.kind !== "uuid") {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass uuid ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }
      if (view.byteWidth !== 16) {
        throw new ParquetError(
          "invalid-input",
          `UUID ColumnView must have byteWidth 16 (got ${view.byteWidth})`,
        );
      }

      return {
        kind: "fixed",
        length,
        validity,
        data: isFullWindow ? view.data : view.data.subarray(offset * 16, (offset + length) * 16),
      };

    case "decimal": {
      validateDecimalViewTarget(view, effectiveTarget);

      let data: Uint8Array;
      if (isFullWindow) {
        data = asByteView(view.data);
      } else if (view.data instanceof Uint8Array) {
        data = view.data.subarray(offset * view.byteWidth, (offset + length) * view.byteWidth);
      } else {
        data = asByteView(view.data.subarray(offset, offset + length));
      }

      return { kind: "fixed", length, validity, data };
    }

    case "utf8": {
      if (!isUtf8Type(effectiveTarget)) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass utf8 ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      const is64 = view.offsets instanceof BigInt64Array;
      const subOffsets = isFullWindow
        ? view.offsets
        : view.offsets.subarray(offset, offset + length + 1);
      const compacted = compactBytesView(subOffsets, view.data, length);

      return {
        kind: is64 ? "bytes64" : "bytes32",
        length,
        validity,
        offsets: asByteView(compacted.offsets),
        data: compacted.data,
        isUtf8: true,
      };
    }

    case "binary": {
      if (
        effectiveTarget.kind !== "binary" &&
        effectiveTarget.kind !== "large-binary" &&
        effectiveTarget.kind !== "binary-view" &&
        effectiveTarget.kind !== "geometry" &&
        effectiveTarget.kind !== "geography"
      ) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass binary ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      const is64 = view.offsets instanceof BigInt64Array;
      const subOffsets = isFullWindow
        ? view.offsets
        : view.offsets.subarray(offset, offset + length + 1);
      const compacted = compactBytesView(subOffsets, view.data, length);
      const rawSource = (view as unknown as Record<symbol, unknown>)[BINARY_SOURCE_TYPE_SYMBOL];
      const sourceType =
        typeof rawSource === "object" &&
        rawSource !== null &&
        ((rawSource as DataType).kind === "geometry" ||
          (rawSource as DataType).kind === "geography")
          ? (rawSource as DataType)
          : undefined;

      return {
        kind: is64 ? "bytes64" : "bytes32",
        length,
        validity,
        offsets: asByteView(compacted.offsets),
        data: compacted.data,
        isUtf8: false,
        ...(sourceType !== undefined ? { sourceType } : {}),
      };
    }

    case "dictionary": {
      const dictValTarget = unwrapDictType(targetType);
      return {
        kind: "dictionary",
        length,
        validity,
        keyType: view.keyType,
        keys: isFullWindow
          ? asByteView(view.keys)
          : asByteView(view.keys.subarray(offset, offset + length)),
        dictionary: packColumnView(view.dictionary, dictValTarget),
      };
    }

    case "fixedSizeList": {
      if (effectiveTarget.kind !== "fixed-size-list" || effectiveTarget.size !== view.listSize) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass fixedSizeList(${view.listSize}) ColumnView to schema type ${JSON.stringify(effectiveTarget)}`,
        );
      }

      return {
        kind: "fixedSizeList",
        length,
        validity,
        listSize: view.listSize,
        values: isFullWindow
          ? packColumnView(view.values, effectiveTarget.item.type)
          : packColumnView(
              view.values,
              effectiveTarget.item.type,
              offset * view.listSize,
              length * view.listSize,
            ),
      };
    }

    case "list": {
      if (!(view.offsets instanceof Int32Array) && !(view.offsets instanceof BigInt64Array)) {
        throw new ParquetError(
          "invalid-input",
          "List ColumnView offsets must be Int32Array or BigInt64Array",
        );
      }

      const is64 = view.offsets instanceof BigInt64Array;
      if (view.sizes !== undefined) {
        const sizesMatch = is64
          ? view.sizes instanceof BigInt64Array
          : view.sizes instanceof Int32Array;
        if (!sizesMatch) {
          throw new ParquetError(
            "invalid-input",
            `ListView ColumnView sizes must be ${is64 ? "BigInt64Array" : "Int32Array"} to match offsets`,
          );
        }

        const expectedKind = is64 ? "large-list-view" : "list-view";
        if (effectiveTarget.kind !== expectedKind) {
          throw new ParquetError(
            "invalid-input",
            `Cannot pass ${expectedKind} ColumnView to schema type ${effectiveTarget.kind}`,
          );
        }

        const subOffsets = isFullWindow
          ? view.offsets
          : view.offsets.subarray(offset, offset + length);
        const subSizes = isFullWindow ? view.sizes : view.sizes.subarray(offset, offset + length);

        return {
          kind: is64 ? "listView64" : "listView32",
          length,
          validity,
          offsets: asByteView(subOffsets),
          sizes: asByteView(subSizes),
          values: packColumnView(view.values, effectiveTarget.item.type),
        };
      }

      const expectedKind = is64 ? "large-list" : "list";
      if (effectiveTarget.kind !== expectedKind) {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass ${expectedKind} ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      const subOffsets = isFullWindow
        ? view.offsets
        : view.offsets.subarray(offset, offset + length + 1);
      let outOffsets: Int32Array | BigInt64Array;
      let childPayload: RawWriteColumnPayload;

      if (length === 0) {
        outOffsets = is64 ? new BigInt64Array(1) : new Int32Array(1);
        childPayload = packColumnView(view.values, effectiveTarget.item.type, 0, 0);
      } else {
        const first = Number(subOffsets[0]!);
        const last = Number(subOffsets[length]!);
        if (
          subOffsets.length < length + 1 ||
          !(first >= 0 && last >= first && last <= view.values.length)
        ) {
          throw new ParquetError(
            "invalid-input",
            `Invalid list ColumnView offsets [${first}, ${last}] for child length ${view.values.length}`,
          );
        }

        if (first > 0) {
          outOffsets = rebaseOffsets(subOffsets, length, first);
          childPayload = packColumnView(
            view.values,
            effectiveTarget.item.type,
            first,
            last - first,
          );
        } else if (last < view.values.length) {
          outOffsets =
            subOffsets.length === length + 1 ? subOffsets : subOffsets.subarray(0, length + 1);
          childPayload = packColumnView(view.values, effectiveTarget.item.type, 0, last);
        } else {
          outOffsets =
            subOffsets.length === length + 1 ? subOffsets : subOffsets.subarray(0, length + 1);
          childPayload = packColumnView(view.values, effectiveTarget.item.type);
        }
      }

      return {
        kind: is64 ? "list64" : "list32",
        length,
        validity,
        offsets: asByteView(outOffsets),
        values: childPayload,
      };
    }

    case "struct": {
      if (effectiveTarget.kind !== "struct") {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass struct ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }

      const fields = effectiveTarget.fields.map((f) => {
        if (!Object.hasOwn(view.fields, f.name)) {
          throw new ParquetError(
            "invalid-input",
            `Struct ColumnView is missing field ${JSON.stringify(f.name)}`,
          );
        }

        const child = view.fields[f.name]!;
        return isFullWindow
          ? packColumnView(child, f.type)
          : packColumnView(child, f.type, offset, length);
      });

      return {
        kind: "struct",
        length,
        validity,
        fields,
      };
    }

    case "map": {
      if (effectiveTarget.kind !== "map") {
        throw new ParquetError(
          "invalid-input",
          `Cannot pass map ColumnView to schema type ${effectiveTarget.kind}`,
        );
      }
      if (!(view.offsets instanceof Int32Array) && !(view.offsets instanceof BigInt64Array)) {
        throw new ParquetError(
          "invalid-input",
          "Map ColumnView offsets must be Int32Array or BigInt64Array",
        );
      }

      const subOffsets = isFullWindow
        ? view.offsets
        : view.offsets.subarray(offset, offset + length + 1);
      let outOffsets: Int32Array;
      let keysPayload: RawWriteColumnPayload;
      let valsPayload: RawWriteColumnPayload;

      if (length === 0) {
        outOffsets = new Int32Array(1);
        keysPayload = packColumnView(view.keys, effectiveTarget.key.type, 0, 0);
        valsPayload = packColumnView(view.values, effectiveTarget.value.type, 0, 0);
      } else {
        const first = Number(subOffsets[0]!);
        const last = Number(subOffsets[length]!);
        if (
          subOffsets.length < length + 1 ||
          !(first >= 0 && last >= first && last <= view.keys.length && last <= view.values.length)
        ) {
          throw new ParquetError(
            "invalid-input",
            `Invalid map ColumnView offsets [${first}, ${last}]`,
          );
        }

        const activeLen = last - first;
        if (activeLen > I32_OFFSET_MAX) {
          throw new ParquetError("invalid-input", "Map ColumnView exceeds 32-bit entry offset limit");
        }

        if (subOffsets instanceof Int32Array && first === 0) {
          outOffsets =
            subOffsets.length === length + 1 ? subOffsets : subOffsets.subarray(0, length + 1);
        } else if (subOffsets instanceof BigInt64Array) {
          const firstBig = subOffsets[0]!;
          const activeBig = BigInt(activeLen);
          outOffsets = new Int32Array(length + 1);
          let prev = 0n;

          for (let i = 0; i <= length; i += 1) {
            const rel = subOffsets[i]! - firstBig;
            if (rel < prev || rel > activeBig) {
              throw new ParquetError(
                "invalid-input",
                `Invalid map ColumnView offset at index ${i}`,
              );
            }
            prev = rel;
            outOffsets[i] = Number(rel);
          }
        } else {
          outOffsets = new Int32Array(length + 1);
          let prev = 0;

          for (let i = 0; i <= length; i += 1) {
            const rel = subOffsets[i]! - first;
            if (rel < prev || rel > activeLen) {
              throw new ParquetError(
                "invalid-input",
                `Invalid map ColumnView offset at index ${i}`,
              );
            }
            prev = rel;
            outOffsets[i] = rel;
          }
        }

        keysPayload =
          first === 0 && last === view.keys.length
            ? packColumnView(view.keys, effectiveTarget.key.type)
            : packColumnView(view.keys, effectiveTarget.key.type, first, activeLen);
        valsPayload =
          first === 0 && last === view.values.length
            ? packColumnView(view.values, effectiveTarget.value.type)
            : packColumnView(view.values, effectiveTarget.value.type, first, activeLen);
      }

      return {
        kind: "list32",
        length,
        validity,
        offsets: asByteView(outOffsets),
        keys: keysPayload,
        values: valsPayload,
      };
    }

    default: {
      const unexpected: never = view;
      throw new ParquetError(
        "invalid-input",
        `Unsupported ColumnView kind ${JSON.stringify((unexpected as { kind?: unknown }).kind)}`,
      );
    }
  }
}
