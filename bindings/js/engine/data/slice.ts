import type { ColumnView, NumericTypedArray } from "@par1/core";
import { sliceBitmap } from "@par1/core/internal";
import { isValidIndex } from "./buffer.js";
import { countNullBits, intersectBitmaps } from "./decode.js";
import {
  DICT_CACHE_SYMBOL,
  INTERVAL_WIDTH_SYMBOL,
  UTF8_BUF_SYMBOL,
  buildBinaryView,
  buildBooleanView,
  buildDecimalView,
  buildDictView,
  buildFixedBinaryView,
  buildFixedSizeListView,
  buildListView,
  buildMapView,
  buildPrimitiveView,
  buildStructView,
  buildUtf8View,
  getBinarySourceType,
  type InternalDictView,
  type InternalPrimitiveView,
  type InternalUtf8View,
} from "./view.js";

function computeSlicedValidity(
  col: ColumnView,
  offset: number,
  length: number,
): { readonly validity: Uint8Array | null; readonly nullCount: number } {
  if (col.kind === "null") {
    return { validity: null, nullCount: length };
  }
  if (length === 0 || col.validity === null || col.nullCount === 0) {
    return { validity: null, nullCount: 0 };
  }

  const sliced = sliceBitmap(col.validity, offset, length);
  const nulls = countNullBits(sliced, length);
  return nulls === 0 ? { validity: null, nullCount: 0 } : { validity: sliced, nullCount: nulls };
}

/**
 * Shares storage for the rows in `[offset, offset + length)` where possible.
 * Variable-length offsets still refer to the original bytes or child views,
 * so the first offset can be nonzero. Boolean and validity bits must start
 * at bit zero, which requires repacking when the start is between bytes.
 */
export function sliceColumnView(col: ColumnView, offset: number, length: number): ColumnView {
  if (offset === 0 && length === col.length) {
    return col;
  }

  const { validity, nullCount } = computeSlicedValidity(col, offset, length);

  switch (col.kind) {
    case "null":
      return {
        kind: "null",
        length,
        nullCount: length,
        validity: null,
        at: (i) => (isValidIndex(i, length) ? null : undefined),
        toArray: () => new Array<null>(length).fill(null),
      };

    case "boolean":
      return buildBooleanView(length, nullCount, sliceBitmap(col.values, offset, length), validity);

    case "primitive": {
      const internal = col as InternalPrimitiveView;
      let subValues: NumericTypedArray;
      let intervalWidth = internal[INTERVAL_WIDTH_SYMBOL];

      if (col.type === "interval") {
        const width =
          intervalWidth ?? (col.length > 0 ? col.values.byteLength / col.length : 0);
        intervalWidth = width;
        subValues = (col.values as Uint8Array).subarray(
          offset * width,
          (offset + length) * width,
        );
      } else {
        subValues = col.values.subarray(offset, offset + length) as NumericTypedArray;
      }

      return buildPrimitiveView(
        col.type,
        length,
        nullCount,
        subValues,
        validity,
        col.unit,
        col.timezone,
        intervalWidth,
      );
    }

    case "utf8": {
      const internal = col as InternalUtf8View;
      const subOffsets = col.offsets.subarray(offset, offset + length + 1);
      return buildUtf8View(
        length,
        nullCount,
        col.data,
        subOffsets,
        col.isAscii,
        validity,
        internal[UTF8_BUF_SYMBOL],
      );
    }

    case "binary":
      return buildBinaryView(
        length,
        nullCount,
        col.data,
        col.offsets.subarray(offset, offset + length + 1),
        validity,
        getBinarySourceType(col),
      );

    case "fixedSizeBinary":
    case "uuid":
      return buildFixedBinaryView(
        col.kind,
        length,
        nullCount,
        col.byteWidth,
        col.data.subarray(offset * col.byteWidth, (offset + length) * col.byteWidth),
        validity,
      );

    case "decimal": {
      const subData =
        col.data instanceof Uint8Array
          ? col.data.subarray(offset * col.byteWidth, (offset + length) * col.byteWidth)
          : col.data.subarray(offset, offset + length);
      return buildDecimalView(
        length,
        nullCount,
        col.precision,
        col.scale,
        col.byteWidth,
        subData,
        validity,
      );
    }

    case "dictionary": {
      const internal = col as InternalDictView;
      return buildDictView(
        length,
        nullCount,
        col.keyType,
        col.keys.subarray(offset, offset + length) as NumericTypedArray,
        col.dictionary,
        validity,
        internal[DICT_CACHE_SYMBOL],
      );
    }

    case "fixedSizeList":
      return buildFixedSizeListView(
        length,
        nullCount,
        col.listSize,
        sliceColumnView(col.values, offset * col.listSize, length * col.listSize),
        validity,
      );

    case "list": {
      const subOffsets =
        col.sizes !== undefined
          ? col.offsets.subarray(offset, offset + length)
          : col.offsets.subarray(offset, offset + length + 1);
      const subSizes =
        col.sizes !== undefined ? col.sizes.subarray(offset, offset + length) : undefined;
      return buildListView(length, nullCount, subOffsets, subSizes, col.values, validity);
    }

    case "struct": {
      const childViews = col.fieldNames.map((name) =>
        sliceColumnView(col.fields[name]!, offset, length),
      );
      return buildStructView(length, nullCount, col.fieldNames, childViews, validity);
    }

    case "map":
      return buildMapView(
        length,
        nullCount,
        col.offsets.subarray(offset, offset + length + 1),
        col.keys,
        col.values,
        validity,
      );
  }
}

/**
 * Intersects an ancestor struct validity bitmap onto a descendant column view
 * so dotted lookups like `batch.column("request.status")` surface `null` on
 * rows where any enclosing struct is `null`.
 */
export function maskColumnView(col: ColumnView, ancestorValidity: Uint8Array | null): ColumnView {
  if (ancestorValidity === null || col.kind === "null" || col.length === 0) {
    return col;
  }

  const combined = intersectBitmaps(col.validity, ancestorValidity, col.length);
  const nullCount = countNullBits(combined, col.length);
  if (nullCount === 0) {
    return col;
  }

  if (col.validity !== null && nullCount === col.nullCount) {
    let same = true;
    const byteLen = (col.length + 7) >>> 3;

    for (let i = 0; i < byteLen; i += 1) {
      if ((combined![i] ?? 0) !== (col.validity[i] ?? 0)) {
        same = false;
        break;
      }
    }

    if (same) return col;
  }

  const validity = combined;

  switch (col.kind) {
    case "boolean":
      return buildBooleanView(col.length, nullCount, col.values, validity);

    case "primitive": {
      const internal = col as InternalPrimitiveView;
      return buildPrimitiveView(
        col.type,
        col.length,
        nullCount,
        col.values,
        validity,
        col.unit,
        col.timezone,
        internal[INTERVAL_WIDTH_SYMBOL],
      );
    }

    case "utf8": {
      const internal = col as InternalUtf8View;
      return buildUtf8View(
        col.length,
        nullCount,
        col.data,
        col.offsets,
        col.isAscii,
        validity,
        internal[UTF8_BUF_SYMBOL],
      );
    }

    case "binary":
      return buildBinaryView(
        col.length,
        nullCount,
        col.data,
        col.offsets,
        validity,
        getBinarySourceType(col),
      );

    case "fixedSizeBinary":
    case "uuid":
      return buildFixedBinaryView(col.kind, col.length, nullCount, col.byteWidth, col.data, validity);

    case "decimal":
      return buildDecimalView(
        col.length,
        nullCount,
        col.precision,
        col.scale,
        col.byteWidth,
        col.data,
        validity,
      );

    case "dictionary": {
      const internal = col as InternalDictView;
      return buildDictView(
        col.length,
        nullCount,
        col.keyType,
        col.keys,
        col.dictionary,
        validity,
        internal[DICT_CACHE_SYMBOL],
      );
    }

    case "fixedSizeList":
      return buildFixedSizeListView(col.length, nullCount, col.listSize, col.values, validity);

    case "list":
      return buildListView(col.length, nullCount, col.offsets, col.sizes, col.values, validity);

    case "struct": {
      const childViews = col.fieldNames.map((name) => col.fields[name]!);
      return buildStructView(col.length, nullCount, col.fieldNames, childViews, validity);
    }

    case "map":
      return buildMapView(col.length, nullCount, col.offsets, col.keys, col.values, validity);
  }
}
