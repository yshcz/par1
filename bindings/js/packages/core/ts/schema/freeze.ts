import { ParquetError } from "../errors.js";
import type { DataType, Field, Schema } from "./types.js";

/** Matches `par1_ir::schema::MAX_TYPE_DEPTH` (`2 * 256 + 2`). */
const MAX_SCHEMA_DEPTH = 514;

const FROZEN_SCHEMAS = new WeakSet<object>();
const FROZEN_NODES = new WeakSet<object>();

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Marks an already deeply frozen {@link Schema} so {@link snapshotSchema} returns it in O(1). */
export function registerFrozenSchema<S extends Schema>(s: S): S {
  FROZEN_SCHEMAS.add(s);
  return s;
}

/** Deeply freezes a freshly constructed {@link DataType} tree in place (O(N) on shared DAGs). */
export function freezeDataType(ty: DataType): DataType {
  if (FROZEN_NODES.has(ty)) {
    return ty;
  }

  switch (ty.kind) {
    case "list":
    case "large-list":
    case "list-view":
    case "large-list-view":
    case "fixed-size-list":
      freezeField(ty.item);
      break;

    case "struct":
      for (let i = 0; i < ty.fields.length; i += 1) {
        freezeField(ty.fields[i]!);
      }
      Object.freeze(ty.fields);
      break;

    case "map":
      freezeField(ty.key);
      freezeField(ty.value);
      if (ty.entriesMetadata !== undefined) {
        Object.freeze(ty.entriesMetadata);
      }
      break;

    case "dictionary":
      freezeDataType(ty.value);
      break;
  }

  Object.freeze(ty);
  FROZEN_NODES.add(ty);
  return ty;
}

/** Deeply freezes a freshly constructed {@link Field} in place (O(N) on shared DAGs). */
export function freezeField(field: Field): Field {
  if (FROZEN_NODES.has(field)) {
    return field;
  }

  freezeDataType(field.type);
  if (field.metadata !== undefined) {
    Object.freeze(field.metadata);
  }

  Object.freeze(field);
  FROZEN_NODES.add(field);
  return field;
}

/**
 * Deeply freezes a freshly constructed {@link Schema} (and all nested fields,
 * types, and metadata records) in place so its logical meaning cannot mutate
 * after creation.
 */
export function freezeSchema<S extends Schema>(s: S): S {
  if (FROZEN_SCHEMAS.has(s)) {
    return s;
  }

  for (let i = 0; i < s.fields.length; i += 1) {
    freezeField(s.fields[i]!);
  }
  Object.freeze(s.fields);
  if (s.metadata !== undefined) {
    Object.freeze(s.metadata);
  }

  Object.freeze(s);
  FROZEN_SCHEMAS.add(s);
  return s;
}

function snapshotMetadata(value: unknown, allowNull: boolean, label: string): unknown {
  if (value === null && allowNull) {
    return null;
  }
  if (!isPlainRecord(value)) {
    throw new ParquetError("invalid-input", `${label} must be a plain key-value object`);
  }

  const out: Record<string, unknown> = {};
  const keys = Object.keys(value);

  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i]!;
    const v = value[k];
    if (k === "__proto__") {
      Object.defineProperty(out, k, {
        value: v,
        enumerable: true,
        writable: true,
        configurable: true,
      });
    } else {
      out[k] = v;
    }
  }

  return Object.freeze(out);
}

function snapshotFieldArray(rawFields: unknown, depth: number, label: string): readonly unknown[] {
  if (!Array.isArray(rawFields)) {
    throw new ParquetError("invalid-input", `${label} requires a 'fields' array`);
  }

  const len = rawFields.length;
  const out = new Array<unknown>(len);
  for (let i = 0; i < len; i += 1) {
    out[i] = snapshotField(rawFields[i], depth);
  }

  return Object.freeze(out);
}

function snapshotDataType(raw: unknown, depth: number): unknown {
  if (!isPlainRecord(raw)) {
    throw new ParquetError("invalid-input", "DataType must be an object");
  }
  if (depth >= MAX_SCHEMA_DEPTH) {
    throw new ParquetError(
      "invalid-input",
      `Schema type nesting depth exceeds maximum of ${MAX_SCHEMA_DEPTH}`,
    );
  }

  const kind = raw["kind"];
  if (typeof kind !== "string") {
    return Object.freeze(kind !== undefined ? { kind } : {});
  }

  switch (kind) {
    case "timestamp": {
      const unit = raw["unit"];
      const timezone = raw["timezone"];
      return Object.freeze({
        kind,
        ...(unit !== undefined ? { unit } : {}),
        ...(timezone !== undefined ? { timezone } : {}),
      });
    }

    case "time32":
    case "time64":
    case "duration":
    case "interval": {
      const unit = raw["unit"];
      return Object.freeze({
        kind,
        ...(unit !== undefined ? { unit } : {}),
      });
    }

    case "decimal32":
    case "decimal64":
    case "decimal128":
    case "decimal256": {
      const precision = raw["precision"];
      const scale = raw["scale"];
      return Object.freeze({
        kind,
        ...(precision !== undefined ? { precision } : {}),
        ...(scale !== undefined ? { scale } : {}),
      });
    }

    case "fixed-size-binary": {
      const byteWidth = raw["byteWidth"];
      return Object.freeze({
        kind,
        ...(byteWidth !== undefined ? { byteWidth } : {}),
      });
    }

    case "geometry": {
      const crs = raw["crs"];
      const layout = raw["layout"];
      return Object.freeze({
        kind,
        ...(crs !== undefined ? { crs } : {}),
        ...(layout !== undefined ? { layout } : {}),
      });
    }

    case "geography": {
      const crs = raw["crs"];
      const algorithm = raw["algorithm"];
      const layout = raw["layout"];
      return Object.freeze({
        kind,
        ...(crs !== undefined ? { crs } : {}),
        ...(algorithm !== undefined ? { algorithm } : {}),
        ...(layout !== undefined ? { layout } : {}),
      });
    }

    case "list":
    case "large-list":
    case "list-view":
    case "large-list-view": {
      const item = raw["item"];
      return Object.freeze({
        kind,
        ...(item !== undefined ? { item: snapshotField(item, depth + 1) } : {}),
      });
    }

    case "fixed-size-list": {
      const item = raw["item"];
      const size = raw["size"];
      return Object.freeze({
        kind,
        ...(item !== undefined ? { item: snapshotField(item, depth + 1) } : {}),
        ...(size !== undefined ? { size } : {}),
      });
    }

    case "struct": {
      const fields = snapshotFieldArray(raw["fields"], depth + 1, "struct type");
      return Object.freeze({ kind, fields });
    }

    case "map": {
      const key = raw["key"];
      const value = raw["value"];
      const keysSorted = raw["keysSorted"];
      const entriesName = raw["entriesName"];
      const entriesMetadata = raw["entriesMetadata"];

      return Object.freeze({
        kind,
        ...(key !== undefined ? { key: snapshotField(key, depth + 2) } : {}),
        ...(value !== undefined ? { value: snapshotField(value, depth + 2) } : {}),
        ...(keysSorted !== undefined ? { keysSorted } : {}),
        ...(entriesName !== undefined ? { entriesName } : {}),
        ...(entriesMetadata !== undefined
          ? { entriesMetadata: snapshotMetadata(entriesMetadata, false, "Map entriesMetadata") }
          : {}),
      });
    }

    case "dictionary": {
      const key = raw["key"];
      const value = raw["value"];
      const ordered = raw["ordered"];
      return Object.freeze({
        kind,
        ...(key !== undefined ? { key } : {}),
        ...(value !== undefined ? { value: snapshotDataType(value, depth + 1) } : {}),
        ...(ordered !== undefined ? { ordered } : {}),
      });
    }

    default:
      return Object.freeze({ kind });
  }
}

function snapshotField(raw: unknown, depth: number): unknown {
  if (!isPlainRecord(raw)) {
    throw new ParquetError("invalid-input", "Schema field entry must be an object");
  }

  const name = raw["name"];
  const type = raw["type"];
  const nullable = raw["nullable"];
  const fieldId = raw["fieldId"];
  const metadata = raw["metadata"];

  const out: Record<string, unknown> = {};
  if (name !== undefined) out["name"] = name;
  if (type !== undefined) out["type"] = snapshotDataType(type, depth);
  if (nullable !== undefined) out["nullable"] = nullable;
  if (fieldId !== undefined) out["fieldId"] = fieldId;
  if (metadata !== undefined) {
    out["metadata"] = snapshotMetadata(metadata, true, "Field metadata");
  }

  return Object.freeze(out);
}

/**
 * Takes a single deeply frozen snapshot of a caller-supplied {@link Schema}
 * before passing it to both native Rust validation and JS packing, ensuring
 * every property/getter is read at most once and both layers see the exact
 * same immutable schema tree.
 *
 * Schemas already built via `schema()` or reader metadata return as-is in O(1).
 * Malformed structural nodes (non-objects, arrays, functions, sparse entries,
 * or excessive nesting) fail immediately with `ParquetError("invalid-input")`.
 */
export function snapshotSchema<S extends Schema>(s: S): S {
  if (!isPlainRecord(s)) {
    throw new ParquetError("invalid-input", "Schema must be an object with a 'fields' array");
  }
  if (FROZEN_SCHEMAS.has(s)) {
    return s;
  }

  const fields = snapshotFieldArray(
    (s as unknown as Record<string, unknown>)["fields"],
    0,
    "Schema object",
  );

  const rawMeta = (s as unknown as Record<string, unknown>)["metadata"];
  const out: Record<string, unknown> = { fields };
  if (rawMeta !== undefined) {
    out["metadata"] = snapshotMetadata(rawMeta, true, "Schema metadata");
  }

  Object.freeze(out);
  FROZEN_SCHEMAS.add(out);
  return out as unknown as S;
}
