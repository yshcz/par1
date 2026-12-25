import { ParquetError } from "./errors.js";
import type { MaterializeOptions } from "./types.js";

/** Allowed runtime keys for {@link MaterializeOptions}, kept in lockstep via `satisfies`. */
export const MATERIALIZE_OPTION_KEYS: ReadonlySet<string> = new Set(
  Object.keys({
    int64: true,
    timestamps: true,
    decimal: true,
    float16: true,
    uuid: true,
  } satisfies Record<keyof MaterializeOptions, true>),
);

/**
 * Validates that an options argument is either `undefined` or a non-null
 * object whose own enumerable keys all belong to `allowedKeys`. Throws
 * `ParquetError("invalid-input")` on misspelled or unsupported own keys so
 * typos (such as `filters` instead of `filter`) are never silently ignored.
 *
 * Inherited prototype properties (such as class methods or prototype getters)
 * are not checked for unknown keys; known prototype getters are still read by
 * {@link snapshotOptionKeys}.
 */
export function validateOptionKeys(
  options: unknown,
  allowedKeys: ReadonlySet<string>,
  context: string,
): void {
  if (options === undefined) {
    return;
  }

  if (typeof options !== "object" || options === null || Array.isArray(options)) {
    throw new ParquetError("invalid-input", `${context} options must be an object`);
  }

  for (const key of Object.keys(options)) {
    if (!allowedKeys.has(key)) {
      throw new ParquetError(
        "invalid-input",
        `Unknown option ${JSON.stringify(key)} in ${context}`,
      );
    }
  }
}

/**
 * Validates own enumerable keys of `options` against `allowedKeys` and snapshots
 * every defined allowed property (including prototype getters) exactly once into
 * a plain object.
 */
export function snapshotOptionKeys<T extends object>(
  options: unknown,
  allowedKeys: ReadonlySet<string>,
  context: string,
): T | undefined {
  validateOptionKeys(options, allowedKeys, context);
  if (options === undefined) {
    return undefined;
  }

  const target = options as object;
  let out: Record<string, unknown> | undefined;
  for (const key of allowedKeys) {
    const value = Reflect.get(target, key);
    if (value !== undefined) {
      out ??= {};
      out[key] = value;
    }
  }

  return out as T | undefined;
}

/**
 * Returns a shallow copy containing only the defined properties of `options`
 * (including inherited properties) whose keys belong to `allowedKeys`, or
 * `undefined` when no such keys are defined.
 */
export function pickOptionKeys<T extends object>(
  options: object | undefined,
  allowedKeys: ReadonlySet<string>,
): T | undefined {
  if (options === undefined) {
    return undefined;
  }

  let out: Record<string, unknown> | undefined;
  for (const key of allowedKeys) {
    const value = Reflect.get(options, key);
    if (value !== undefined) {
      out ??= {};
      out[key] = value;
    }
  }

  return out as T | undefined;
}
