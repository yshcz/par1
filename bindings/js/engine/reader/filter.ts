import { ParquetError } from "@par1/core";
import { snapshotOptionKeys } from "@par1/core/internal";
import type {
  BoundingBox,
  ColumnRef,
  ConditionExpr,
  FilterExpr,
  FilterInput,
  FilterObject,
  FilterOperatorObject,
  ScalarInput,
} from "./types.js";

/** Internal normalized column selector sent to N-API. */
export type ColumnSelAst =
  | { readonly kind: "col"; readonly name: string }
  | { readonly kind: "name"; readonly name: string }
  | { readonly kind: "path"; readonly path: readonly string[] }
  | { readonly kind: "fieldId"; readonly fieldId: number }
  | { readonly kind: "leaf"; readonly leaf: number }
  | { readonly kind: "rowNumber" }
  | { readonly kind: "rowGroupIndex" };

/** Internal normalized scalar value sent to N-API. */
export type ScalarAst =
  | boolean
  | number
  | bigint
  | string
  | Uint8Array
  | { readonly __par1Scalar: "date"; readonly ms: number };

/** Internal normalized predicate sent to N-API. */
export type PredAst =
  | { readonly kind: "isNull" }
  | { readonly kind: "isNotNull" }
  | { readonly kind: "eq"; readonly value: ScalarAst }
  | { readonly kind: "ne"; readonly value: ScalarAst }
  | {
      readonly kind: "range";
      readonly lower?: { readonly value: ScalarAst; readonly inclusive: boolean } | undefined;
      readonly upper?: { readonly value: ScalarAst; readonly inclusive: boolean } | undefined;
    }
  | { readonly kind: "in"; readonly values: readonly ScalarAst[] }
  | { readonly kind: "notIn"; readonly values: readonly ScalarAst[] }
  | { readonly kind: "startsWith"; readonly value: string | Uint8Array }
  | { readonly kind: "endsWith"; readonly value: string | Uint8Array }
  | { readonly kind: "contains"; readonly value: string | Uint8Array }
  | { readonly kind: "notContains"; readonly value: string | Uint8Array }
  | { readonly kind: "like"; readonly pattern: string | Uint8Array; readonly escape?: string | undefined }
  | { readonly kind: "notLike"; readonly pattern: string | Uint8Array; readonly escape?: string | undefined }
  | { readonly kind: "bboxIntersects"; readonly bbox: BoundingBox };

const FILTER_EXPR_BRAND: unique symbol = Symbol.for("par1.filterExpr") as never;
const MAX_FILTER_DEPTH = 256;
const MAX_FILTER_NODES = 65_536;

interface FilterBudget {
  reserved: number;
}

function reserveFilterNodes(budget: FilterBudget, count: number): void {
  if (count > MAX_FILTER_NODES - budget.reserved) {
    throw new ParquetError(
      "invalid-input",
      `Filter expression node count exceeds maximum of ${MAX_FILTER_NODES}`,
    );
  }
  budget.reserved += count;
}

/** Internal normalized filter AST passed directly to Rust `parse_filter_expr`. */
export type FilterAst =
  | { readonly [FILTER_EXPR_BRAND]: true; readonly op: "and"; readonly children: readonly FilterAst[] }
  | { readonly [FILTER_EXPR_BRAND]: true; readonly op: "or"; readonly children: readonly FilterAst[] }
  | { readonly [FILTER_EXPR_BRAND]: true; readonly op: "not"; readonly child: FilterAst }
  | {
      readonly [FILTER_EXPR_BRAND]: true;
      readonly op: "cond";
      readonly column: ColumnSelAst;
      readonly pred: PredAst;
      readonly nullAllowed: boolean;
    };

function normalizeScalar(value: unknown): ScalarAst {
  if (
    typeof value === "boolean" ||
    typeof value === "number" ||
    typeof value === "bigint" ||
    typeof value === "string" ||
    value instanceof Uint8Array
  ) {
    return value;
  }

  if (value instanceof Date || Object.prototype.toString.call(value) === "[object Date]") {
    return { __par1Scalar: "date", ms: (value as Date).getTime() };
  }

  throw new ParquetError(
    "invalid-input",
    `Unsupported filter scalar value: ${String(value)}`,
  );
}

const BBOX_KEYS: ReadonlySet<string> = new Set(
  Object.keys({
    xmin: true,
    xmax: true,
    ymin: true,
    ymax: true,
    zmin: true,
    zmax: true,
    mmin: true,
    mmax: true,
  } satisfies Record<keyof BoundingBox, true>),
);

function normalizeBoundingBox(value: unknown, opName: string): BoundingBox {
  if (
    typeof value !== "object" ||
    value === null ||
    Array.isArray(value) ||
    value instanceof Uint8Array ||
    value instanceof Date ||
    Object.prototype.toString.call(value) === "[object Date]"
  ) {
    throw new ParquetError("invalid-input", `${opName} requires a BoundingBox object`);
  }

  const snap = snapshotOptionKeys<Record<string, unknown>>(value, BBOX_KEYS, opName);
  const xmin = snap?.["xmin"];
  const xmax = snap?.["xmax"];
  const ymin = snap?.["ymin"];
  const ymax = snap?.["ymax"];
  if (
    typeof xmin !== "number" ||
    typeof xmax !== "number" ||
    typeof ymin !== "number" ||
    typeof ymax !== "number"
  ) {
    throw new ParquetError(
      "invalid-input",
      `${opName} requires numeric xmin, xmax, ymin, and ymax`,
    );
  }

  const zmin = snap?.["zmin"];
  const zmax = snap?.["zmax"];
  if ((zmin !== undefined) !== (zmax !== undefined)) {
    throw new ParquetError(
      "invalid-input",
      `${opName} requires both zmin and zmax when specifying a Z range`,
    );
  }
  if (zmin !== undefined && (typeof zmin !== "number" || typeof zmax !== "number")) {
    throw new ParquetError("invalid-input", `${opName} zmin and zmax must be numbers`);
  }

  const mmin = snap?.["mmin"];
  const mmax = snap?.["mmax"];
  if ((mmin !== undefined) !== (mmax !== undefined)) {
    throw new ParquetError(
      "invalid-input",
      `${opName} requires both mmin and mmax when specifying an M range`,
    );
  }
  if (mmin !== undefined && (typeof mmin !== "number" || typeof mmax !== "number")) {
    throw new ParquetError("invalid-input", `${opName} mmin and mmax must be numbers`);
  }

  return {
    xmin,
    xmax,
    ymin,
    ymax,
    ...(zmin !== undefined ? { zmin, zmax: zmax as number } : {}),
    ...(mmin !== undefined ? { mmin, mmax: mmax as number } : {}),
  };
}

function normalizeBytesArg(value: unknown, opName: string): string | Uint8Array {
  if (typeof value === "string" || value instanceof Uint8Array) {
    return value;
  }

  throw new ParquetError(
    "invalid-input",
    `${opName} requires a string or Uint8Array`,
  );
}

function makeCondAst(column: ColumnSelAst, pred: PredAst, nullAllowed = false): FilterAst {
  return {
    [FILTER_EXPR_BRAND]: true,
    op: "cond",
    column,
    pred,
    nullAllowed,
  };
}

function makeCondition(
  column: ColumnSelAst,
  pred: PredAst,
  nullAllowed = false,
): ConditionExpr {
  const node: FilterAst & { orNull(): ConditionExpr } = {
    [FILTER_EXPR_BRAND]: true,
    op: "cond",
    column,
    pred,
    nullAllowed,

    orNull(): ConditionExpr {
      return makeCondition(column, pred, true);
    },
  };

  return node as unknown as ConditionExpr;
}

function makeColumnRef(column: ColumnSelAst): ColumnRef {
  return {
    eq(value: ScalarInput): ConditionExpr {
      return makeCondition(column, { kind: "eq", value: normalizeScalar(value) });
    },

    ne(value: ScalarInput): ConditionExpr {
      return makeCondition(column, { kind: "ne", value: normalizeScalar(value) });
    },

    lt(value: ScalarInput): ConditionExpr {
      return makeCondition(column, {
        kind: "range",
        upper: { value: normalizeScalar(value), inclusive: false },
      });
    },

    le(value: ScalarInput): ConditionExpr {
      return makeCondition(column, {
        kind: "range",
        upper: { value: normalizeScalar(value), inclusive: true },
      });
    },

    gt(value: ScalarInput): ConditionExpr {
      return makeCondition(column, {
        kind: "range",
        lower: { value: normalizeScalar(value), inclusive: false },
      });
    },

    ge(value: ScalarInput): ConditionExpr {
      return makeCondition(column, {
        kind: "range",
        lower: { value: normalizeScalar(value), inclusive: true },
      });
    },

    between(low: ScalarInput, high: ScalarInput): ConditionExpr {
      return makeCondition(column, {
        kind: "range",
        lower: { value: normalizeScalar(low), inclusive: true },
        upper: { value: normalizeScalar(high), inclusive: true },
      });
    },

    isIn(values: readonly ScalarInput[]): ConditionExpr {
      return makeCondition(column, {
        kind: "in",
        values: values.map(normalizeScalar),
      });
    },

    notIn(values: readonly ScalarInput[]): ConditionExpr {
      return makeCondition(column, {
        kind: "notIn",
        values: values.map(normalizeScalar),
      });
    },

    isNull(): ConditionExpr {
      return makeCondition(column, { kind: "isNull" });
    },

    isNotNull(): ConditionExpr {
      return makeCondition(column, { kind: "isNotNull" });
    },

    startsWith(prefix: string | Uint8Array): ConditionExpr {
      return makeCondition(column, { kind: "startsWith", value: normalizeBytesArg(prefix, "startsWith") });
    },

    endsWith(suffix: string | Uint8Array): ConditionExpr {
      return makeCondition(column, { kind: "endsWith", value: normalizeBytesArg(suffix, "endsWith") });
    },

    contains(needle: string | Uint8Array): ConditionExpr {
      return makeCondition(column, { kind: "contains", value: normalizeBytesArg(needle, "contains") });
    },

    notContains(needle: string | Uint8Array): ConditionExpr {
      return makeCondition(column, { kind: "notContains", value: normalizeBytesArg(needle, "notContains") });
    },

    like(pattern: string | Uint8Array, escape?: string): ConditionExpr {
      return makeCondition(column, {
        kind: "like",
        pattern: normalizeBytesArg(pattern, "like"),
        escape,
      });
    },

    notLike(pattern: string | Uint8Array, escape?: string): ConditionExpr {
      return makeCondition(column, {
        kind: "notLike",
        pattern: normalizeBytesArg(pattern, "notLike"),
        escape,
      });
    },

    bboxIntersects(bbox: BoundingBox): ConditionExpr {
      return makeCondition(column, {
        kind: "bboxIntersects",
        bbox: normalizeBoundingBox(bbox, "bboxIntersects"),
      });
    },
  };
}

/**
 * References a top-level output field or named virtual column. An exact name wins,
 * even if it contains dots. Otherwise a dotted string names a physical Parquet path.
 *
 * For example, `col("user.id")` can select a top-level field named `"user.id"`. The
 * explicit path `colPath(["user", "id"])` selects the nested field.
 */
export function col(nameOrPath: string): ColumnRef {
  return makeColumnRef({ kind: "col", name: nameOrPath });
}

/**
 * Matches original Parquet names, one per path segment. A dot inside a segment is
 * literal. The path stays the same when a requested schema renames fields.
 */
export function colPath(segments: readonly string[]): ColumnRef {
  return makeColumnRef({ kind: "path", path: [...segments] });
}

/**
 * References a readable field by its Parquet field ID. Comparisons require a unique
 * primitive match. Null checks can also match a group.
 */
export function colFieldId(fieldId: number): ColumnRef {
  return makeColumnRef({ kind: "fieldId", fieldId });
}

/**
 * References a physical leaf by its zero-based index in the file. Projection does
 * not renumber leaves.
 */
export function colLeaf(leaf: number): ColumnRef {
  return makeColumnRef({ kind: "leaf", leaf });
}

/**
 * The original zero-based file row number. Filtering and offsets on named virtual
 * columns leave this value unchanged.
 */
export function rowNumber(): ColumnRef {
  return makeColumnRef({ kind: "rowNumber" });
}

/**
 * The original zero-based group index, even when the scan visits groups in a
 * different order.
 */
export function rowGroupIndex(): ColumnRef {
  return makeColumnRef({ kind: "rowGroupIndex" });
}

/** Requires all conditions to pass. An empty conjunction is true. */
export function and(...expressions: readonly FilterInput[]): FilterExpr {
  const children = expressions.map((expr) => compileFilterInput(expr));
  const node: FilterAst = { [FILTER_EXPR_BRAND]: true, op: "and", children };
  return node as unknown as FilterExpr;
}

/**
 * Passes if any condition is true, even when another result is unknown. An empty
 * disjunction is false.
 */
export function or(...expressions: readonly FilterInput[]): FilterExpr {
  const children = expressions.map((expr) => compileFilterInput(expr));
  const node: FilterAst = { [FILTER_EXPR_BRAND]: true, op: "or", children };
  return node as unknown as FilterExpr;
}

/**
 * Reverses true and false. A comparison with a null value remains unknown under
 * negation, so the row still fails the filter.
 *
 * @example
 * ```ts
 * import { p } from "@par1/par1/reader";
 *
 * const score = p.col("score");
 * const below = p.not(score.ge(90)); // Excludes null scores.
 * const belowOrMissing = score.lt(90).orNull(); // Includes null scores.
 * ```
 */
export function not(expression: FilterInput): FilterExpr {
  const node: FilterAst = {
    [FILTER_EXPR_BRAND]: true,
    op: "not",
    child: compileFilterInput(expression),
  };

  return node as unknown as FilterExpr;
}

function isFilterAst(value: unknown): value is FilterAst {
  return (
    typeof value === "object" &&
    value !== null &&
    Object.hasOwn(value, FILTER_EXPR_BRAND) &&
    (value as Record<symbol, unknown>)[FILTER_EXPR_BRAND] === true
  );
}

function isPlainOperatorObject(value: unknown): value is FilterOperatorObject {
  if (
    typeof value !== "object" ||
    value === null ||
    value instanceof Uint8Array ||
    value instanceof Date ||
    Array.isArray(value) ||
    Object.prototype.toString.call(value) === "[object Date]"
  ) {
    return false;
  }

  const keys = Object.keys(value);
  return keys.length > 0 && keys.every((k) => k.startsWith("$"));
}

function compileFieldOperators(
  column: ColumnSelAst,
  ops: FilterOperatorObject,
  depth: number,
  budget: FilterBudget,
  inImplicitAnd: boolean,
): FilterAst[] {
  if (Object.hasOwn(ops, "$orNull") && typeof ops.$orNull !== "boolean") {
    throw new ParquetError("invalid-input", "$orNull operator requires a boolean");
  }

  const nullAllowed = ops.$orNull === true;
  const entries = Object.entries(ops);
  let opCount = 0;
  for (const [key] of entries) {
    if (key !== "$orNull") {
      opCount += 1;
    }
  }
  if (opCount === 0) {
    throw new ParquetError(
      "invalid-input",
      "Filter operator object must contain at least one predicate operator",
    );
  }

  if (inImplicitAnd) {
    if (opCount > 1) {
      reserveFilterNodes(budget, opCount - 1);
    }
  } else if (opCount > 1) {
    if (depth + 1 >= MAX_FILTER_DEPTH) {
      throw new ParquetError(
        "invalid-input",
        `Filter expression nesting depth exceeds maximum of ${MAX_FILTER_DEPTH}`,
      );
    }
    reserveFilterNodes(budget, opCount);
  }

  const out: FilterAst[] = [];

  for (const [key, val] of entries) {
    if (key === "$orNull") {
      continue;
    }
    if (val === undefined) {
      throw new ParquetError(
        "invalid-input",
        `Filter operator ${JSON.stringify(key)} cannot be undefined`,
      );
    }

    switch (key) {
      case "$eq":
        out.push(
          val === null
            ? makeCondAst(column, { kind: "isNull" })
            : makeCondAst(column, { kind: "eq", value: normalizeScalar(val) }, nullAllowed),
        );
        break;

      case "$ne":
        out.push(
          val === null
            ? makeCondAst(column, { kind: "isNotNull" })
            : makeCondAst(column, { kind: "ne", value: normalizeScalar(val) }, nullAllowed),
        );
        break;

      case "$lt":
        out.push(
          makeCondAst(
            column,
            { kind: "range", upper: { value: normalizeScalar(val), inclusive: false } },
            nullAllowed,
          ),
        );
        break;

      case "$lte":
        out.push(
          makeCondAst(
            column,
            { kind: "range", upper: { value: normalizeScalar(val), inclusive: true } },
            nullAllowed,
          ),
        );
        break;

      case "$gt":
        out.push(
          makeCondAst(
            column,
            { kind: "range", lower: { value: normalizeScalar(val), inclusive: false } },
            nullAllowed,
          ),
        );
        break;

      case "$gte":
        out.push(
          makeCondAst(
            column,
            { kind: "range", lower: { value: normalizeScalar(val), inclusive: true } },
            nullAllowed,
          ),
        );
        break;

      case "$in":
        if (!Array.isArray(val)) {
          throw new ParquetError("invalid-input", "$in operator requires an array");
        }
        out.push(
          makeCondAst(column, { kind: "in", values: val.map(normalizeScalar) }, nullAllowed),
        );
        break;

      case "$nin":
        if (!Array.isArray(val)) {
          throw new ParquetError("invalid-input", "$nin operator requires an array");
        }
        out.push(
          makeCondAst(column, { kind: "notIn", values: val.map(normalizeScalar) }, nullAllowed),
        );
        break;

      case "$startsWith":
        out.push(
          makeCondAst(
            column,
            { kind: "startsWith", value: normalizeBytesArg(val, "$startsWith") },
            nullAllowed,
          ),
        );
        break;

      case "$endsWith":
        out.push(
          makeCondAst(
            column,
            { kind: "endsWith", value: normalizeBytesArg(val, "$endsWith") },
            nullAllowed,
          ),
        );
        break;

      case "$contains":
        out.push(
          makeCondAst(
            column,
            { kind: "contains", value: normalizeBytesArg(val, "$contains") },
            nullAllowed,
          ),
        );
        break;

      case "$notContains":
        out.push(
          makeCondAst(
            column,
            { kind: "notContains", value: normalizeBytesArg(val, "$notContains") },
            nullAllowed,
          ),
        );
        break;

      case "$like":
        out.push(
          makeCondAst(
            column,
            { kind: "like", pattern: normalizeBytesArg(val, "$like") },
            nullAllowed,
          ),
        );
        break;

      case "$notLike":
        out.push(
          makeCondAst(
            column,
            { kind: "notLike", pattern: normalizeBytesArg(val, "$notLike") },
            nullAllowed,
          ),
        );
        break;

      case "$bboxIntersects":
        out.push(
          makeCondAst(
            column,
            { kind: "bboxIntersects", bbox: normalizeBoundingBox(val, "$bboxIntersects") },
            nullAllowed,
          ),
        );
        break;

      case "$isNull":
        if (typeof val !== "boolean") {
          throw new ParquetError("invalid-input", "$isNull operator requires a boolean");
        }
        out.push(makeCondAst(column, { kind: val ? "isNull" : "isNotNull" }));
        break;

      default:
        throw new ParquetError("invalid-input", `Unknown filter operator ${JSON.stringify(key)}`);
    }
  }

  return out;
}

function compileLogicalArray(
  op: "and" | "or",
  value: unknown,
  depth: number,
  budget: FilterBudget,
): FilterAst {
  if (!Array.isArray(value)) {
    throw new ParquetError("invalid-input", `$${op} requires an array of filters`);
  }
  reserveFilterNodes(budget, value.length);
  const childDepth = depth + 1;
  const children: FilterAst[] = new Array(value.length);
  for (let i = 0; i < value.length; i += 1) {
    children[i] = compileFilterInputNode(value[i] as FilterInput, childDepth, budget);
  }
  return { [FILTER_EXPR_BRAND]: true, op, children };
}

function compileNotNode(value: unknown, depth: number, budget: FilterBudget): FilterAst {
  reserveFilterNodes(budget, 1);
  return {
    [FILTER_EXPR_BRAND]: true,
    op: "not",
    child: compileFilterInputNode(value as FilterInput, depth + 1, budget),
  };
}

function compileFilterInputNode(
  input: FilterInput,
  depth: number,
  budget: FilterBudget,
): FilterAst {
  if (depth >= MAX_FILTER_DEPTH) {
    throw new ParquetError(
      "invalid-input",
      `Filter expression nesting depth exceeds maximum of ${MAX_FILTER_DEPTH}`,
    );
  }
  if (isFilterAst(input)) {
    return input;
  }
  if (typeof input !== "object" || input === null || Array.isArray(input)) {
    throw new ParquetError("invalid-input", "Filter must be a FilterExpr or plain object");
  }

  const entries = Object.entries(input as FilterObject);
  if (entries.length === 0) {
    return { [FILTER_EXPR_BRAND]: true, op: "and", children: [] };
  }

  if (entries.length === 1 && entries[0] !== undefined) {
    const [key, value] = entries[0];
    if (value === undefined) {
      throw new ParquetError(
        "invalid-input",
        `Filter condition for ${JSON.stringify(key)} cannot be undefined; pass null or { $isNull: true } to match nulls`,
      );
    }
    if (key === "$and") {
      return compileLogicalArray("and", value, depth, budget);
    }
    if (key === "$or") {
      return compileLogicalArray("or", value, depth, budget);
    }
    if (key === "$not") {
      return compileNotNode(value, depth, budget);
    }
    if (key.startsWith("$")) {
      throw new ParquetError(
        "invalid-input",
        `Unknown top-level filter operator ${JSON.stringify(key)}`,
      );
    }

    const column: ColumnSelAst = { kind: "col", name: key };
    if (value === null) {
      return makeCondAst(column, { kind: "isNull" });
    }
    if (isPlainOperatorObject(value)) {
      const ops = compileFieldOperators(column, value, depth, budget, false);
      if (ops.length === 1 && ops[0] !== undefined) {
        return ops[0];
      }
      return { [FILTER_EXPR_BRAND]: true, op: "and", children: ops };
    }
    return makeCondAst(column, { kind: "eq", value: normalizeScalar(value) });
  }

  const childDepth = depth + 1;
  if (childDepth >= MAX_FILTER_DEPTH) {
    throw new ParquetError(
      "invalid-input",
      `Filter expression nesting depth exceeds maximum of ${MAX_FILTER_DEPTH}`,
    );
  }
  reserveFilterNodes(budget, entries.length);
  const children: FilterAst[] = [];

  for (const [key, value] of entries) {
    if (value === undefined) {
      throw new ParquetError(
        "invalid-input",
        `Filter condition for ${JSON.stringify(key)} cannot be undefined; pass null or { $isNull: true } to match nulls`,
      );
    }

    if (key === "$and") {
      children.push(compileLogicalArray("and", value, childDepth, budget));
      continue;
    }

    if (key === "$or") {
      children.push(compileLogicalArray("or", value, childDepth, budget));
      continue;
    }

    if (key === "$not") {
      children.push(compileNotNode(value, childDepth, budget));
      continue;
    }

    if (key.startsWith("$")) {
      throw new ParquetError(
        "invalid-input",
        `Unknown top-level filter operator ${JSON.stringify(key)}`,
      );
    }

    const column: ColumnSelAst = { kind: "col", name: key };
    if (value === null) {
      children.push(makeCondAst(column, { kind: "isNull" }));
    } else if (isPlainOperatorObject(value)) {
      children.push(...compileFieldOperators(column, value, childDepth, budget, true));
    } else {
      children.push(makeCondAst(column, { kind: "eq", value: normalizeScalar(value) }));
    }
  }

  return { [FILTER_EXPR_BRAND]: true, op: "and", children };
}

/**
 * Normalizes builder expressions and object shorthand into the tree consumed by the
 * native reader. Literal conversion waits for the file schema.
 */
export function compileFilterInput(input: FilterInput): FilterAst {
  if (isFilterAst(input)) {
    return input;
  }
  return compileFilterInputNode(input, 0, { reserved: 1 });
}
