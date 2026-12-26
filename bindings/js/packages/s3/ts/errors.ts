import { ParquetError, isParquetError } from "@par1/core";
import { abortError, toParquetError } from "@par1/core/internal";

interface S3ErrorShape {
  readonly name?: unknown;
  readonly message?: unknown;
  readonly code?: unknown;
  readonly Code?: unknown;
  readonly ContentRange?: unknown;
  readonly $metadata?: { readonly httpStatusCode?: unknown } | undefined;
  readonly $response?: { readonly headers?: Readonly<Record<string, unknown>> } | undefined;
}

function asObject(value: unknown): S3ErrorShape | null {
  return typeof value === "object" && value !== null ? (value as S3ErrorShape) : null;
}

/** Returns true when an AWS SDK or S3-compatible error represents HTTP 416 / InvalidRange. */
export function isInvalidRangeError(err: unknown): boolean {
  const obj = asObject(err);
  if (obj === null) {
    return false;
  }

  return (
    obj.$metadata?.httpStatusCode === 416 ||
    obj.name === "InvalidRange" ||
    obj.Code === "InvalidRange"
  );
}

/** Returns true when an S3-compatible store reports HTTP 501 / NotImplemented. */
export function isNotImplementedError(err: unknown): boolean {
  const obj = asObject(err);
  if (obj === null) {
    return false;
  }

  return (
    obj.$metadata?.httpStatusCode === 501 ||
    obj.name === "NotImplemented" ||
    obj.Code === "NotImplemented"
  );
}

/** Returns true when S3 reports HTTP 412 / PreconditionFailed. */
export function isPreconditionFailedError(err: unknown): boolean {
  const obj = asObject(err);
  if (obj === null) {
    return false;
  }

  return (
    obj.$metadata?.httpStatusCode === 412 ||
    obj.name === "PreconditionFailed" ||
    obj.Code === "PreconditionFailed"
  );
}

/** Extracts a `Content-Range` header attached to an S3 error response, if any. */
export function extractContentRangeFromError(err: unknown): string | null {
  const obj = asObject(err);
  if (obj === null) {
    return null;
  }

  if (typeof obj.ContentRange === "string") {
    return obj.ContentRange;
  }

  const headers = obj.$response?.headers;
  if (typeof headers === "object" && headers !== null) {
    const value = headers["content-range"] ?? headers["Content-Range"];
    if (typeof value === "string") {
      return value;
    }
  }

  return null;
}

/** Maps an S3 or runtime error to a `ParquetError` with code `"aborted"` or `"io"`. */
export function mapS3Error(err: unknown, signal?: AbortSignal): ParquetError {
  if (signal?.aborted) {
    return abortError(signal);
  }
  if (isParquetError(err)) {
    return toParquetError(err);
  }

  const obj = asObject(err);
  if (obj !== null) {
    const name = typeof obj.name === "string" ? obj.name : "";
    const code = typeof obj.code === "string" ? obj.code : "";
    const message =
      typeof obj.message === "string" && obj.message.length > 0
        ? obj.message
        : name || "S3 operation failed";

    if (
      name === "AbortError" ||
      name === "TimeoutError" ||
      code === "ABORT_ERR" ||
      code === "Cancelled"
    ) {
      return new ParquetError("aborted", message, { cause: err });
    }

    return new ParquetError("io", message, { cause: err });
  }

  return new ParquetError("io", String(err), { cause: err });
}
