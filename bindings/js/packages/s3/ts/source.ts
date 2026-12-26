import {
  GetObjectCommand,
  HeadObjectCommand,
  type GetObjectCommandInput,
  type HeadObjectCommandInput,
} from "@aws-sdk/client-s3";
import { ParquetError, type SuffixReadResult } from "@par1/core";
import { abortError, raceWithAbort, throwIfAborted } from "@par1/core/internal";
import {
  extractContentRangeFromError,
  isInvalidRangeError,
  isNotImplementedError,
  isPreconditionFailedError,
  mapS3Error,
} from "./errors.js";
import type { S3ReadSource, S3SourceOptions } from "./types.js";
import { resolveLocation } from "./uri.js";

const RANGE_HEADER_RE = /^bytes (\d+)-(\d+)\/(\d+)$/i;
const UNSATISFIED_RANGE_RE = /^bytes \*\/(\d+)$/i;

interface ParsedContentRange {
  readonly start: number;
  readonly end: number;
  readonly total: number;
}

function parseContentRange(header: string | undefined | null): ParsedContentRange | null {
  if (typeof header !== "string") {
    return null;
  }

  const m = RANGE_HEADER_RE.exec(header.trim());
  if (m === null) {
    return null;
  }

  const start = Number(m[1]);
  const end = Number(m[2]);
  const total = Number(m[3]);
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    !Number.isSafeInteger(total) ||
    start > end ||
    end >= total
  ) {
    return null;
  }

  return { start, end, total };
}

function parseSuffixContentRange(header: string | undefined | null): ParsedContentRange | null {
  const parsed = parseContentRange(header);
  if (parsed === null || parsed.end !== parsed.total - 1) {
    return null;
  }
  return parsed;
}

function parseTotalFrom416ContentRange(header: string | undefined | null): number | null {
  if (typeof header !== "string") {
    return null;
  }

  const m = UNSATISFIED_RANGE_RE.exec(header.trim());
  if (m === null) {
    return null;
  }

  const total = Number(m[1]);
  return Number.isSafeInteger(total) && total >= 0 ? total : null;
}

interface SdkBodyLike {
  transformToByteArray?(): Promise<Uint8Array>;
  arrayBuffer?(): Promise<ArrayBuffer>;
  destroy?(): void;
  cancel?(): Promise<void> | void;
  [Symbol.asyncIterator]?(): AsyncIterator<unknown>;
}

async function closeBody(body: unknown): Promise<void> {
  if (typeof body !== "object" || body === null) {
    return;
  }

  const candidate = body as SdkBodyLike;
  try {
    if (typeof candidate.destroy === "function") {
      candidate.destroy();
    } else if (typeof candidate.cancel === "function") {
      await candidate.cancel();
    }
  } catch {
    // Ignore cleanup errors on already-closed response streams.
  }
}

async function bodyToUint8Array(body: unknown, signal?: AbortSignal): Promise<Uint8Array> {
  if (body === undefined || body === null) {
    return new Uint8Array(0);
  }
  if (body instanceof Uint8Array) {
    return body;
  }
  if (body instanceof ArrayBuffer) {
    return new Uint8Array(body);
  }

  if (typeof body === "object") {
    const candidate = body as SdkBodyLike;
    if (typeof candidate.transformToByteArray === "function") {
      return await raceWithAbort(candidate.transformToByteArray(), signal);
    }
    if (typeof candidate.arrayBuffer === "function") {
      const ab = await raceWithAbort(candidate.arrayBuffer(), signal);
      return new Uint8Array(ab);
    }

    const getIter = candidate[Symbol.asyncIterator];
    if (typeof getIter === "function") {
      const parts: Uint8Array[] = [];
      let total = 0;
      const iter = getIter.call(candidate);

      try {
        while (true) {
          throwIfAborted(signal);
          const next = await raceWithAbort(iter.next(), signal);
          if (next.done) {
            break;
          }

          const val = next.value;
          const chunk =
            val instanceof Uint8Array
              ? val
              : val instanceof ArrayBuffer
                ? new Uint8Array(val)
                : ArrayBuffer.isView(val)
                  ? new Uint8Array(val.buffer, val.byteOffset, val.byteLength)
                  : null;
          if (chunk === null) {
            throw new ParquetError("io", "S3 response body stream yielded non-binary chunk");
          }
          if (chunk.byteLength > 0) {
            parts.push(chunk);
            total += chunk.byteLength;
          }
        }
      } catch (err) {
        try {
          await iter.return?.();
        } catch {
          // Ignore iterator cleanup errors while unwinding.
        }
        await closeBody(body);
        throw err;
      }

      if (parts.length === 0) {
        return new Uint8Array(0);
      }
      if (parts.length === 1) {
        return parts[0]!;
      }

      const out = new Uint8Array(total);
      let pos = 0;
      for (const part of parts) {
        out.set(part, pos);
        pos += part.byteLength;
      }

      return out;
    }
  }
  throw new ParquetError("io", "Unsupported S3 response body type");
}

function validateNonEmptyOption(name: string, value: string | undefined): void {
  if (value !== undefined && (typeof value !== "string" || value.length === 0)) {
    throw new ParquetError("invalid-input", `S3SourceOptions.${name} must be a non-empty string`);
  }
}

/**
 * Creates an {@link AsyncReadSource} backed by Amazon S3 or any S3-compatible
 * object store using an AWS SDK v3 `S3Client`.
 *
 * Construction performs no network I/O. Opening a file uses a single suffix
 * range request (`Range: bytes=-N`) to obtain both the file size and Parquet
 * footer in one round trip, falling back to `HeadObject` plus a bounded range
 * when a store does not support suffix ranges or returns HTTP 416. Supplying
 * `byteLength` skips size discovery altogether.
 *
 * Automatic ETag pinning (`pinETag: true`) is enabled by default whenever
 * neither `ifMatch` nor `versionId` is supplied, preventing torn reads if the
 * target object is overwritten while a scan is active. Pass `pinETag: false`
 * to opt out.
 *
 * @example
 * ```ts
 * import { S3Client } from "@aws-sdk/client-s3";
 * import { p } from "@par1/par1";
 * import { s3 } from "@par1/s3";
 *
 * const client = new S3Client({ region: "us-east-1" });
 * const source = s3.createSource({
 *   client,
 *   uri: "s3://my-bucket/events/2026.parquet",
 * });
 *
 * await using file = await p.openParquet(source);
 * for await (const batch of file.scan({ columns: ["id", "score"] })) {
 *   console.log(batch.numRows);
 * }
 * ```
 */
export function createSource(options: S3SourceOptions): S3ReadSource {
  if (typeof options !== "object" || options === null) {
    throw new ParquetError("invalid-input", "createSource requires an options object");
  }

  const { client } = options;
  if (typeof client !== "object" || client === null || typeof client.send !== "function") {
    throw new ParquetError(
      "invalid-input",
      "S3SourceOptions.client must be an S3Client-compatible object with a send() method",
    );
  }

  const { bucket, key } = resolveLocation(options);

  const knownByteLength = options.byteLength;
  if (
    knownByteLength !== undefined &&
    (!Number.isSafeInteger(knownByteLength) || knownByteLength < 0)
  ) {
    throw new ParquetError(
      "invalid-input",
      `S3SourceOptions.byteLength must be a non-negative safe integer (got ${knownByteLength})`,
    );
  }

  validateNonEmptyOption("ifMatch", options.ifMatch);
  validateNonEmptyOption("versionId", options.versionId);
  validateNonEmptyOption("expectedBucketOwner", options.expectedBucketOwner);

  const hints = options.hints ?? "remote";
  const versionId = options.versionId;
  const expectedBucketOwner = options.expectedBucketOwner;
  const requestPayer = options.requestPayer;

  const shouldPinETag =
    (options.pinETag ?? (versionId === undefined)) && options.ifMatch === undefined;
  let activeIfMatch: string | undefined = options.ifMatch;

  function recordETag(etag: unknown): void {
    if (!shouldPinETag || typeof etag !== "string" || etag.length === 0) {
      return;
    }
    if (activeIfMatch === undefined) {
      activeIfMatch = etag;
    } else if (activeIfMatch !== etag) {
      throw new ParquetError(
        "io",
        `S3 object ETag changed mid-read (expected ${activeIfMatch}, got ${etag}); pass pinETag: false to disable ETag pinning`,
      );
    }
  }

  async function verifyS3ETag(
    res: { readonly ETag?: unknown; readonly Body?: unknown } | undefined,
  ): Promise<void> {
    try {
      recordETag(res?.ETag);
    } catch (err) {
      await closeBody(res?.Body);
      throw err;
    }
  }

  function mapS3SourceError(err: unknown, signal?: AbortSignal): ParquetError {
    const mapped = mapS3Error(err, signal);
    if (
      shouldPinETag &&
      activeIfMatch !== undefined &&
      mapped.code === "io" &&
      isPreconditionFailedError(err)
    ) {
      return new ParquetError(
        "io",
        `${mapped.message} (S3 object changed mid-read; pass pinETag: false to disable ETag pinning)`,
        { cause: err },
      );
    }

    return mapped;
  }

  function buildGetInput(range: string): GetObjectCommandInput {
    const input: GetObjectCommandInput = {
      Bucket: bucket,
      Key: key,
      Range: range,
    };
    if (activeIfMatch !== undefined) input.IfMatch = activeIfMatch;
    if (versionId !== undefined) input.VersionId = versionId;
    if (expectedBucketOwner !== undefined) input.ExpectedBucketOwner = expectedBucketOwner;
    if (requestPayer !== undefined) input.RequestPayer = requestPayer;

    return input;
  }

  function buildHeadInput(): HeadObjectCommandInput {
    const input: HeadObjectCommandInput = {
      Bucket: bucket,
      Key: key,
    };
    if (activeIfMatch !== undefined) input.IfMatch = activeIfMatch;
    if (versionId !== undefined) input.VersionId = versionId;
    if (expectedBucketOwner !== undefined) input.ExpectedBucketOwner = expectedBucketOwner;
    if (requestPayer !== undefined) input.RequestPayer = requestPayer;

    return input;
  }

  async function headObjectSize(signal?: AbortSignal): Promise<number> {
    const reqOpts = signal !== undefined ? { abortSignal: signal } : undefined;
    const headRes = await client.send(new HeadObjectCommand(buildHeadInput()), reqOpts);
    recordETag(headRes?.ETag);

    const size: unknown = headRes?.ContentLength;
    if (typeof size !== "number" || !Number.isSafeInteger(size) || size < 0) {
      throw new ParquetError(
        "io",
        "S3 HeadObject response did not include a valid ContentLength",
      );
    }

    return size;
  }

  async function readAt(
    offset: number,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    throwIfAborted(signal);
    if (!Number.isSafeInteger(offset) || offset < 0) {
      throw new ParquetError(
        "invalid-input",
        `readAt offset must be a non-negative safe integer (got ${offset})`,
      );
    }
    if (!Number.isSafeInteger(length) || length < 0) {
      throw new ParquetError(
        "invalid-input",
        `readAt length must be a non-negative safe integer (got ${length})`,
      );
    }
    if (!Number.isSafeInteger(offset + length)) {
      throw new ParquetError(
        "invalid-input",
        `readAt range ${offset}..${offset + length} exceeds safe integer bounds`,
      );
    }

    if (knownByteLength !== undefined && offset + length > knownByteLength) {
      throw new ParquetError(
        "eof",
        `Range ${offset}..${offset + length} ends past the end of the ${knownByteLength}-byte S3 object`,
      );
    }

    if (length === 0) {
      return new Uint8Array(0);
    }

    const endInclusive = offset + length - 1;
    const rangeHeader = `bytes=${offset}-${endInclusive}`;
    const reqOpts = signal !== undefined ? { abortSignal: signal } : undefined;

    try {
      const res = await client.send(new GetObjectCommand(buildGetInput(rangeHeader)), reqOpts);
      await verifyS3ETag(res);
      const bytes = await bodyToUint8Array(res?.Body, signal);

      const httpStatus: unknown = res?.$metadata?.httpStatusCode;
      const contentRange: unknown = res?.ContentRange;

      if (typeof contentRange === "string") {
        const parsed = parseContentRange(contentRange);
        if (parsed !== null && (parsed.start !== offset || parsed.end !== endInclusive)) {
          throw new ParquetError(
            "eof",
            `S3 range response for ${rangeHeader} returned ${contentRange}`,
          );
        }
        if (bytes.byteLength !== length) {
          throw new ParquetError(
            "eof",
            `Short S3 range response for ${rangeHeader}: expected ${length} bytes, got ${bytes.byteLength}`,
          );
        }

        return bytes;
      }

      if (httpStatus === 200) {
        if (offset + length > bytes.byteLength) {
          throw new ParquetError(
            "eof",
            `S3 full response too short for ${rangeHeader} (object size ${bytes.byteLength})`,
          );
        }

        return offset === 0 && length === bytes.byteLength
          ? bytes
          : bytes.subarray(offset, offset + length);
      }

      if (bytes.byteLength !== length) {
        throw new ParquetError(
          "eof",
          `Short S3 range response for ${rangeHeader}: expected ${length} bytes, got ${bytes.byteLength}`,
        );
      }

      return bytes;
    } catch (err) {
      if (signal?.aborted) {
        throw abortError(signal);
      }
      if (isInvalidRangeError(err)) {
        throw new ParquetError(
          "eof",
          `S3 rejected range ${rangeHeader} as unsatisfiable`,
          { cause: err },
        );
      }

      throw mapS3SourceError(err, signal);
    }
  }

  async function readSuffix(
    length: number,
    signal?: AbortSignal,
  ): Promise<SuffixReadResult> {
    throwIfAborted(signal);
    if (!Number.isFinite(length) || length < 0) {
      throw new ParquetError(
        "invalid-input",
        `readSuffix length must be a non-negative finite number (got ${length})`,
      );
    }

    const reqLen = Math.floor(length);

    if (knownByteLength !== undefined) {
      const tailLen = Math.min(knownByteLength, reqLen);
      const data =
        tailLen === 0
          ? new Uint8Array(0)
          : await readAt(knownByteLength - tailLen, tailLen, signal);
      return { fileSize: knownByteLength, data };
    }

    try {
      if (reqLen === 0) {
        const fileSize = await headObjectSize(signal);
        return { fileSize, data: new Uint8Array(0) };
      }

      const reqOpts = signal !== undefined ? { abortSignal: signal } : undefined;
      let fallbackNeeded = false;

      try {
        const res = await client.send(
          new GetObjectCommand(buildGetInput(`bytes=-${reqLen}`)),
          reqOpts,
        );
        await verifyS3ETag(res);

        const parsed = parseSuffixContentRange(res?.ContentRange);
        if (parsed !== null) {
          const data = await bodyToUint8Array(res?.Body, signal);
          const expectedLen = parsed.end - parsed.start + 1;
          if (data.byteLength !== expectedLen) {
            throw new ParquetError(
              "eof",
              `Short S3 suffix range response: Content-Range advertised ${expectedLen} bytes, got ${data.byteLength}`,
            );
          }

          return { fileSize: parsed.total, data };
        }

        if (res?.$metadata?.httpStatusCode === 200) {
          const full = await bodyToUint8Array(res?.Body, signal);
          const start = Math.max(0, full.byteLength - reqLen);
          return {
            fileSize: full.byteLength,
            data: start === 0 ? full : full.subarray(start),
          };
        }

        await closeBody(res?.Body);
        fallbackNeeded = true;
      } catch (err) {
        if (signal?.aborted) {
          throw abortError(signal);
        }
        if (isInvalidRangeError(err)) {
          const totalFrom416 = parseTotalFrom416ContentRange(extractContentRangeFromError(err));
          if (totalFrom416 !== null) {
            const tailLen = Math.min(totalFrom416, reqLen);
            const data =
              tailLen === 0
                ? new Uint8Array(0)
                : await readAt(totalFrom416 - tailLen, tailLen, signal);
            return { fileSize: totalFrom416, data };
          }

          fallbackNeeded = true;
        } else if (isNotImplementedError(err)) {
          fallbackNeeded = true;
        } else {
          throw err;
        }
      }

      if (fallbackNeeded) {
        const fileSize = await headObjectSize(signal);
        const tailLen = Math.min(fileSize, reqLen);
        const data =
          tailLen === 0
            ? new Uint8Array(0)
            : await readAt(fileSize - tailLen, tailLen, signal);
        return { fileSize, data };
      }

      throw new ParquetError("io", "S3 suffix read did not produce a result");
    } catch (err) {
      throw mapS3SourceError(err, signal);
    }
  }

  return {
    byteLength: knownByteLength,
    hints,
    readAt,
    readSuffix,
  };
}
