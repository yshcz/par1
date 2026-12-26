import { ParquetError } from "@par1/core";
import type { S3ObjectLocation, S3ParsedUri } from "./types.js";

const S3_SCHEME_RE = /^s3:\/\//i;
const WHITESPACE_RE = /\s/;

/**
 * Parses an `s3://bucket/key` string into its bucket and object key.
 *
 * The object key is preserved verbatim without percent-decoding or `.`/`..`
 * path normalization, matching AWS CLI, DuckDB, Spark, and Hive partition keys
 * (for example `ts=2024-01-01 00%3A00%3A00/...` or `sale=50%/...`).
 *
 * Rejects missing buckets, empty keys, credentials, ports, query strings, and
 * fragments so callers do not silently embed query options such as `versionId`
 * into an object key. For keys that literally contain `?` or `#`, pass
 * `{ bucket, key }` directly instead of a URI.
 */
export function parseUri(uri: string): S3ParsedUri {
  if (typeof uri !== "string" || !S3_SCHEME_RE.test(uri)) {
    throw new ParquetError(
      "invalid-input",
      "Expected an s3://bucket/key string",
    );
  }

  const rest = uri.slice(5);
  if (rest.includes("?") || rest.includes("#")) {
    throw new ParquetError(
      "invalid-input",
      "S3 URI must not include query parameters or fragments; pass bucket/key and versionId options directly",
    );
  }

  const slash = rest.indexOf("/");
  if (slash <= 0) {
    throw new ParquetError(
      "invalid-input",
      "S3 URI must include both a bucket and an object key (s3://bucket/key)",
    );
  }

  const bucket = rest.slice(0, slash);
  const key = rest.slice(slash + 1);
  if (
    bucket.includes("@") ||
    bucket.includes(":") ||
    WHITESPACE_RE.test(bucket)
  ) {
    throw new ParquetError(
      "invalid-input",
      `Invalid S3 bucket name in URI: ${JSON.stringify(bucket)}`,
    );
  }
  if (key.length === 0) {
    throw new ParquetError("invalid-input", "S3 URI is missing an object key");
  }

  return { bucket, key };
}

/** Validates and normalizes either `{ bucket, key }` or `{ uri }` into `{ bucket, key }`. */
export function resolveLocation(location: S3ObjectLocation): S3ParsedUri {
  const hasUri = location.uri !== undefined;
  const hasBucket = location.bucket !== undefined;
  const hasKey = location.key !== undefined;

  if (hasUri) {
    if (hasBucket || hasKey) {
      throw new ParquetError(
        "invalid-input",
        "Specify either uri or bucket/key, not both",
      );
    }

    return parseUri(location.uri);
  }

  if (
    typeof location.bucket !== "string" ||
    location.bucket.length === 0 ||
    location.bucket.includes("/") ||
    WHITESPACE_RE.test(location.bucket)
  ) {
    throw new ParquetError(
      "invalid-input",
      "S3 options require a non-empty bucket name without slashes or whitespace",
    );
  }
  if (typeof location.key !== "string" || location.key.length === 0) {
    throw new ParquetError("invalid-input", "S3 options require a non-empty object key");
  }

  return { bucket: location.bucket, key: location.key };
}
