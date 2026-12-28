import type { ColumnBatch } from "./types.js";

/** Internal brand symbol identifying a genuine `@par1/par1` {@link ColumnBatch}. */
export const COLUMN_BATCH_BRAND: symbol = Symbol.for("par1.columnBatch");

/**
 * Internal symbol attaching the originating geospatial {@link DataType}
 * (`geometry` or `geography`) to a reader-produced `BinaryColumnView` so
 * writers preserve and validate input geospatial semantics across
 * `writeBatch()`, `writeColumns()`, slicing, and split reader/writer packages.
 */
export const BINARY_SOURCE_TYPE_SYMBOL: symbol = Symbol.for("par1.binarySourceType");

/** Runtime brand guard distinguishing genuine `@par1/par1` {@link ColumnBatch} instances from plain objects. */
export function isColumnBatchLike(value: unknown): value is ColumnBatch {
  return (
    typeof value === "object" &&
    value !== null &&
    Object.hasOwn(value, COLUMN_BATCH_BRAND) &&
    (value as Record<symbol, unknown>)[COLUMN_BATCH_BRAND] === true
  );
}

/**
 * Detects plain JS wrappers or custom objects shaped like a {@link ColumnBatch}
 * that do not carry the genuine `@par1/par1` batch brand, so writer entrypoints
 * reject them explicitly instead of misclassifying them as row/column maps.
 */
export function isUnbrandedBatchLike(value: unknown): boolean {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const cand = value as Record<string, unknown>;
  return (
    typeof cand["numRows"] === "number" &&
    typeof cand["numColumns"] === "number" &&
    typeof cand["column"] === "function" &&
    typeof cand["slice"] === "function" &&
    typeof cand["toRows"] === "function"
  );
}

export const UNBRANDED_BATCH_MSG =
  "Expected a ColumnBatch created by @par1/par1; wrapped or custom ColumnBatch-like objects are not supported";
