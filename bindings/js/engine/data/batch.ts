import {
  ParquetError,
  type ColumnBatch,
  type ColumnView,
  type DictColumnView,
  type MaterializeOptions,
  type Schema,
} from "@par1/core";
import {
  COLUMN_BATCH_BRAND,
  MATERIALIZE_OPTION_KEYS,
  sliceBitmap,
  snapshotOptionKeys,
} from "@par1/core/internal";
import type { RawBatchPayload } from "../native/reader-types.js";
import { setOwnProperty } from "./buffer.js";
import { intersectBitmaps, isBitValid } from "./decode.js";
import { maskColumnView, sliceColumnView } from "./slice.js";
import { buildColumnView, getDictCache, isPlainDirectNumeric } from "./view.js";

// Each slice keeps the original views and an absolute row offset. Chained
// slices only pay for slicing a column when that column is first accessed.
function createWindowedBatch<S extends Schema = Schema>(
  schema: S,
  views: readonly ColumnView[],
  rowOffset: number,
  numRows: number,
): ColumnBatch<S> {
  const names = schema.fields.map((f) => f.name);
  let hasProtoName = false;
  const nameToIndex = new Map<string, number>();

  for (let i = 0; i < names.length; i += 1) {
    const name = names[i]!;
    if (name === "__proto__") {
      hasProtoName = true;
    }
    if (!nameToIndex.has(name)) {
      nameToIndex.set(name, i);
    }
  }

  const slicedCache = new Array<ColumnView | undefined>(views.length);

  const getColumnByIndex = (idx: number): ColumnView => {
    const cached = slicedCache[idx];
    if (cached !== undefined) {
      return cached;
    }

    const base = views[idx];
    if (base === undefined) {
      throw new ParquetError(
        "invalid-input",
        `Column index ${idx} out of bounds (batch has ${views.length} columns)`,
      );
    }

    const resolved =
      rowOffset === 0 && numRows === base.length
        ? base
        : sliceColumnView(base, rowOffset, numRows);

    slicedCache[idx] = resolved;
    return resolved;
  };

  const getColumn = (nameOrIndex: string | number): ColumnView => {
    if (typeof nameOrIndex === "number") {
      if (!Number.isInteger(nameOrIndex)) {
        throw new ParquetError(
          "invalid-input",
          `Column index must be an integer (got ${nameOrIndex})`,
        );
      }
      return getColumnByIndex(nameOrIndex);
    }

    const idx = nameToIndex.get(nameOrIndex);
    if (idx !== undefined) {
      return getColumnByIndex(idx);
    }

    // Convenience dotted lookup into nested struct columns (e.g. "request.city"),
    // navigating before slicing and propagating enclosing struct null masks.
    if (nameOrIndex.includes(".")) {
      const parts = nameOrIndex.split(".");
      const rootIdx = nameToIndex.get(parts[0]!);

      if (rootIdx !== undefined) {
        let cur: ColumnView = views[rootIdx]!;
        let ancestorValidity: Uint8Array | null = null;
        let ok = true;

        for (let p = 1; p < parts.length; p += 1) {
          if (cur.kind !== "struct") {
            ok = false;
            break;
          }

          ancestorValidity = intersectBitmaps(ancestorValidity, cur.validity, cur.length);
          const next = cur.fields[parts[p]!];
          if (next === undefined) {
            ok = false;
            break;
          }
          cur = next;
        }

        if (ok) {
          const slicedChild =
            rowOffset === 0 && numRows === cur.length
              ? cur
              : sliceColumnView(cur, rowOffset, numRows);
          if (ancestorValidity === null) {
            return slicedChild;
          }

          const slicedAncestor =
            rowOffset === 0 && numRows === cur.length
              ? ancestorValidity
              : sliceBitmap(ancestorValidity, rowOffset, numRows);
          return maskColumnView(slicedChild, slicedAncestor);
        }
      }
    }

    throw new ParquetError(
      "invalid-input",
      `Batch has no column named ${JSON.stringify(nameOrIndex)}`,
    );
  };

  function* rowsIter(options?: MaterializeOptions): IterableIterator<Record<string, unknown>> {
    const colCount = names.length;
    const cols = new Array<ColumnView>(colCount);
    const dictTables = new Array<unknown[] | null>(colCount);

    for (let c = 0; c < colCount; c += 1) {
      const col = getColumnByIndex(c);
      cols[c] = col;
      dictTables[c] = col.kind === "dictionary" ? getDictCache(col, options) : null;
    }

    for (let r = 0; r < numRows; r += 1) {
      const rec: Record<string, unknown> = {};
      if (hasProtoName) {
        for (let c = 0; c < colCount; c += 1) {
          const col = cols[c]!;
          const dict = dictTables[c];
          const val =
            dict !== null && dict !== undefined
              ? isBitValid((col as DictColumnView).validity, r)
                ? dict[Number((col as DictColumnView).keys[r]!)]
                : null
              : col.at(r, options);
          setOwnProperty(rec, names[c]!, val);
        }
      } else {
        for (let c = 0; c < colCount; c += 1) {
          const col = cols[c]!;
          const dict = dictTables[c];
          if (dict !== null && dict !== undefined) {
            const dCol = col as DictColumnView;
            rec[names[c]!] = isBitValid(dCol.validity, r) ? dict[Number(dCol.keys[r]!)] : null;
          } else {
            rec[names[c]!] = col.at(r, options);
          }
        }
      }

      yield rec;
    }
  }

  function rows(options?: MaterializeOptions): IterableIterator<Record<string, unknown>> {
    const snapped = snapshotOptionKeys<MaterializeOptions>(
      options,
      MATERIALIZE_OPTION_KEYS,
      "ColumnBatch.rows()",
    );
    return rowsIter(snapped);
  }

  function toRows(options?: MaterializeOptions): Record<string, unknown>[] {
    const snapped = snapshotOptionKeys<MaterializeOptions>(
      options,
      MATERIALIZE_OPTION_KEYS,
      "ColumnBatch.toRows()",
    );
    const colCount = names.length;
    const sources = new Array<ArrayLike<unknown>>(colCount);

    for (let c = 0; c < colCount; c += 1) {
      const col = getColumnByIndex(c);
      if (col.kind === "primitive" && col.validity === null && isPlainDirectNumeric(col)) {
        sources[c] = col.values as ArrayLike<unknown>;
      } else {
        sources[c] = col.toArray(snapped);
      }
    }

    const out = new Array<Record<string, unknown>>(numRows);
    if (hasProtoName) {
      for (let r = 0; r < numRows; r += 1) {
        const rec: Record<string, unknown> = {};
        for (let c = 0; c < colCount; c += 1) {
          setOwnProperty(rec, names[c]!, sources[c]![r]);
        }
        out[r] = rec;
      }
    } else {
      for (let r = 0; r < numRows; r += 1) {
        const rec: Record<string, unknown> = {};
        for (let c = 0; c < colCount; c += 1) {
          rec[names[c]!] = sources[c]![r];
        }
        out[r] = rec;
      }
    }

    return out;
  }

  const batchObj = {
    numRows,
    numColumns: views.length,
    schema,

    column: getColumn,
    columns(): Readonly<Record<string, ColumnView>> {
      const map: Record<string, ColumnView> = Object.create(null) as Record<string, ColumnView>;
      for (let i = 0; i < names.length; i += 1) {
        map[names[i]!] = getColumnByIndex(i);
      }
      return Object.freeze(map);
    },

    rows,
    toRows,

    slice(offset: number, length?: number): ColumnBatch<S> {
      if (Number.isNaN(offset) || (length !== undefined && Number.isNaN(length))) {
        throw new ParquetError(
          "invalid-input",
          "ColumnBatch.slice() offset and length must not be NaN",
        );
      }

      const start = Math.max(0, Math.min(numRows, Math.trunc(offset)));
      const maxLen = numRows - start;
      const len =
        length === undefined ? maxLen : Math.max(0, Math.min(maxLen, Math.trunc(length)));

      if (start === 0 && len === numRows) {
        return batch;
      }
      return createWindowedBatch<S>(schema, views, rowOffset + start, len);
    },
  };

  Object.defineProperty(batchObj, COLUMN_BATCH_BRAND, {
    value: true,
    enumerable: false,
    writable: false,
    configurable: false,
  });

  const batch = batchObj as unknown as ColumnBatch<S>;
  return batch;
}

/** Reconstructs a JS {@link ColumnBatch} from a raw native batch payload and cached scan schema. */
export function buildColumnBatch<S extends Schema = Schema>(
  raw: RawBatchPayload,
  schema: S,
): ColumnBatch<S> {
  const views = raw.columns.map((c, i) =>
    buildColumnView(c, raw.slab, raw.externals, schema.fields[i]?.type),
  );
  return createWindowedBatch<S>(schema, views, 0, raw.numRows);
}
