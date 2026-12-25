/**
 * Stable categories for handling failures across native and JavaScript operations.
 * Cancellation uses `"aborted"`.
 */
export type ParquetErrorCode =
  | "invalid-input"
  | "io"
  | "eof"
  | "unsupported-codec"
  | "checksum-mismatch"
  | "not-implemented"
  | "allocation"
  | "general"
  | "aborted";

const VALID_ERROR_CODES: Readonly<Record<ParquetErrorCode, true>> = {
  "invalid-input": true,
  io: true,
  eof: true,
  "unsupported-codec": true,
  "checksum-mismatch": true,
  "not-implemented": true,
  allocation: true,
  general: true,
  aborted: true,
};

const PARQUET_ERROR_BRAND: symbol = Symbol.for("par1.parquetError");

const PREFIX = "[par1:";

/**
 * An error from a Parquet operation. The code identifies the failure category, while
 * the message describes this occurrence. A wrapped error or cancellation reason may
 * be available as `cause`.
 */
export class ParquetError extends Error {
  /** A stable category such as `"invalid-input"`, `"io"` or `"aborted"`. */
  readonly code: ParquetErrorCode;

  constructor(code: ParquetErrorCode, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "ParquetError";
    this.code = code;
    Object.defineProperty(this, PARQUET_ERROR_BRAND, {
      value: true,
      enumerable: false,
      writable: false,
      configurable: false,
    });
  }
}

/**
 * Returns `true` when `error` is a {@link ParquetError}, including instances
 * created by another loaded copy or realm of `@par1/core`.
 */
export function isParquetError(error: unknown): error is ParquetError {
  if (error instanceof ParquetError) {
    return true;
  }
  if (typeof error !== "object" || error === null) {
    return false;
  }

  const cand = error as Record<PropertyKey, unknown>;
  return (
    cand[PARQUET_ERROR_BRAND] === true &&
    typeof cand["code"] === "string" &&
    Object.hasOwn(VALID_ERROR_CODES, cand["code"]) &&
    typeof cand["message"] === "string"
  );
}

interface ErrorLike {
  readonly name: string;
  readonly message: string;
  readonly code?: unknown;
  readonly cause?: unknown;
}

function asErrorLike(error: unknown): ErrorLike | null {
  if (error instanceof Error) {
    return error as ErrorLike;
  }
  if (typeof DOMException !== "undefined" && error instanceof DOMException) {
    return error as ErrorLike;
  }
  if (typeof error === "object" && error !== null) {
    const candidate = error as Record<string, unknown>;
    if (typeof candidate["name"] === "string" && typeof candidate["message"] === "string") {
      return {
        name: candidate["name"],
        message: candidate["message"],
        code: candidate["code"],
        cause: candidate["cause"],
      };
    }
  }

  return null;
}

/**
 * Converts a native addon error, cross-copy `ParquetError`, `DOMException`, or
 * runtime exception into a {@link ParquetError} without losing an existing code
 * or `cause`.
 */
export function toParquetError(error: unknown): ParquetError {
  if (error instanceof ParquetError) {
    return error;
  }
  if (isParquetError(error)) {
    const cause = (error as { readonly cause?: unknown }).cause;
    return new ParquetError(
      error.code,
      error.message,
      cause !== undefined ? { cause } : { cause: error },
    );
  }

  const errLike = asErrorLike(error);
  if (errLike !== null) {
    if (
      errLike.name === "AbortError" ||
      errLike.name === "TimeoutError" ||
      errLike.code === "ABORT_ERR" ||
      errLike.code === "Cancelled"
    ) {
      return new ParquetError("aborted", errLike.message || "Operation aborted", {
        cause: error,
      });
    }

    const msg = errLike.message;
    if (msg.startsWith(PREFIX)) {
      const end = msg.indexOf("] ", PREFIX.length);
      if (end > PREFIX.length) {
        const candidate = msg.slice(PREFIX.length, end);
        if (Object.hasOwn(VALID_ERROR_CODES, candidate)) {
          return new ParquetError(
            candidate as ParquetErrorCode,
            msg.slice(end + 2),
            { cause: error },
          );
        }
      }
    }

    return new ParquetError("general", msg, { cause: error });
  }

  return new ParquetError("general", String(error), { cause: error });
}
