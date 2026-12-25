import { ParquetError, isParquetError } from "@par1/core";
import { abortError, raceWithAbort, throwIfAborted, toParquetError } from "@par1/core/internal";
import type {
  AsyncBufferInput,
  AsyncBufferSource,
  AsyncBufferSourceOptions,
  BlobLike,
  HttpSource,
  HttpSourceOptions,
  SuffixReadResult,
} from "./types.js";

function normalizeSourceError(err: unknown): ParquetError {
  const mapped = toParquetError(err);
  if (mapped.code === "general" && !isParquetError(err)) {
    return new ParquetError("io", mapped.message, { cause: err });
  }
  return mapped;
}

const SUFFIX_RANGE_RE = /^bytes (\d+)-(\d+)\/(\d+)$/i;
const UNSATISFIED_RANGE_RE = /^bytes \*\/(\d+)$/i;
const DIGITS_RE = /^\d+$/;

interface ParsedContentRange {
  readonly start: number;
  readonly end: number;
  readonly total: number;
}

function parseSuffixContentRange(header: string | null): ParsedContentRange | null {
  if (!header) return null;
  const m = SUFFIX_RANGE_RE.exec(header.trim());
  if (!m) return null;

  const start = Number(m[1]);
  const end = Number(m[2]);
  const total = Number(m[3]);
  if (
    !Number.isSafeInteger(start) ||
    !Number.isSafeInteger(end) ||
    !Number.isSafeInteger(total) ||
    start > end ||
    end !== total - 1
  ) {
    return null;
  }

  return { start, end, total };
}

function parseTotalFrom416ContentRange(header: string | null): number | null {
  if (!header) return null;
  const m = UNSATISFIED_RANGE_RE.exec(header.trim());
  if (!m) return null;

  const total = Number(m[1]);
  return Number.isSafeInteger(total) && total >= 0 ? total : null;
}

function parseContentLength(header: string | null): number | null {
  if (header === null) return null;
  const trimmed = header.trim();
  if (!DIGITS_RE.test(trimmed)) return null;

  const value = Number(trimmed);
  return Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function buildHeaders(
  baseHeaders: Readonly<Record<string, string>>,
  range?: string,
  ifMatch?: string,
): Headers {
  const headers = new Headers(baseHeaders);
  if (range !== undefined) {
    headers.set("Range", range);
  }
  if (ifMatch !== undefined && !headers.has("if-match")) {
    headers.set("If-Match", ifMatch);
  }

  return headers;
}

async function cancelBody(res: Response): Promise<void> {
  try {
    await res.body?.cancel();
  } catch {
    // Ignore cancellation errors on already-closed streams.
  }
}

function toUint8Array(buf: ArrayBuffer | Uint8Array): Uint8Array {
  if (buf instanceof Uint8Array) {
    return buf;
  }
  return new Uint8Array(buf);
}

function isBlobLike(value: AsyncBufferInput): value is BlobLike {
  return (
    "size" in value &&
    typeof (value as BlobLike).size === "number" &&
    typeof (value as BlobLike).arrayBuffer === "function"
  );
}

/**
 * Creates an HTTP range source with optional headers and a custom fetch
 * implementation. A suffix request can return the tail and file size together. If
 * the server cannot supply both, the source may issue a HEAD request and another
 * range request.
 *
 * A server that ignores Range and returns 200 can cause a full download for each
 * read. A known `byteLength` bypasses size discovery. The scan scheduler uses the
 * source hints to combine nearby reads.
 */
export function createHttpSource(
  url: string | URL,
  options?: HttpSourceOptions,
): HttpSource {
  const urlString = typeof url === "string" ? url : url.toString();
  const fetchFn = options?.fetch ?? globalThis.fetch;
  if (typeof fetchFn !== "function") {
    throw new ParquetError(
      "not-implemented",
      "Global fetch is unavailable; supply options.fetch to createHttpSource()",
    );
  }

  const knownByteLength = options?.byteLength;
  if (
    knownByteLength !== undefined &&
    (!Number.isSafeInteger(knownByteLength) || knownByteLength < 0)
  ) {
    throw new ParquetError(
      "invalid-input",
      `HttpSourceOptions.byteLength must be a non-negative safe integer (got ${knownByteLength})`,
    );
  }

  const baseHeaders: Readonly<Record<string, string>> = options?.headers ?? {};
  const hints = options?.hints ?? "remote";
  if (
    options?.ifMatch !== undefined &&
    (typeof options.ifMatch !== "string" || options.ifMatch.trim().length === 0)
  ) {
    throw new ParquetError(
      "invalid-input",
      "HttpSourceOptions.ifMatch must be a non-empty string when provided",
    );
  }

  const headerIfMatch = new Headers(baseHeaders).get("if-match")?.trim() || undefined;
  const optionIfMatch = options?.ifMatch?.trim();
  if (optionIfMatch !== undefined && headerIfMatch !== undefined) {
    throw new ParquetError(
      "invalid-input",
      'Cannot specify both HttpSourceOptions.ifMatch and an "If-Match" header',
    );
  }

  const callerIfMatch = optionIfMatch ?? headerIfMatch;
  const shouldPinETag = options?.pinETag ?? callerIfMatch === undefined;
  let activeIfMatch: string | undefined = optionIfMatch;
  let pinnedETag: string | undefined;

  function recordETag(etagHeader: string | null): void {
    if (!shouldPinETag) {
      return;
    }

    const etag = etagHeader?.trim();
    if (!etag) {
      return;
    }

    if (pinnedETag === undefined) {
      pinnedETag = etag;
      // Only send strong ETags in If-Match per RFC 9110, and never override a
      // caller-supplied If-Match precondition.
      if (callerIfMatch === undefined && !etag.startsWith("W/")) {
        activeIfMatch = etag;
      }
    } else if (pinnedETag !== etag) {
      throw new ParquetError(
        "io",
        `HTTP resource ETag changed mid-read (expected ${pinnedETag}, got ${etag}); pass pinETag: false to disable ETag pinning`,
      );
    }
  }

  async function verifyResponseETag(res: Response): Promise<void> {
    try {
      recordETag(res.headers.get("etag"));
    } catch (err) {
      await cancelBody(res);
      throw err;
    }
  }

  function preconditionError(context: string): ParquetError {
    if (callerIfMatch === undefined && pinnedETag !== undefined) {
      return new ParquetError(
        "io",
        `${context} failed with status 412 (remote resource changed mid-read; pass pinETag: false to disable ETag pinning)`,
      );
    }

    return new ParquetError(
      "io",
      `${context} failed with status 412 (If-Match precondition failed)`,
    );
  }

  async function readAt(
    offset: number,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    throwIfAborted(signal);
    if (length === 0) {
      return new Uint8Array(0);
    }

    const endInclusive = offset + length - 1;
    try {
      const init: RequestInit = {
        method: "GET",
        headers: buildHeaders(baseHeaders, `bytes=${offset}-${endInclusive}`, activeIfMatch),
      };
      if (signal !== undefined) {
        init.signal = signal;
      }

      const res = await fetchFn(urlString, init);
      if (res.status === 206) {
        await verifyResponseETag(res);
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (bytes.byteLength !== length) {
          throw new ParquetError(
            "eof",
            `Short HTTP range response for bytes=${offset}-${endInclusive}: expected ${length}, got ${bytes.byteLength}`,
          );
        }
        return bytes;
      }

      if (res.status === 200) {
        await verifyResponseETag(res);
        const full = new Uint8Array(await res.arrayBuffer());
        if (offset + length > full.byteLength) {
          throw new ParquetError(
            "eof",
            `HTTP response too short for bytes=${offset}-${endInclusive} (file size ${full.byteLength})`,
          );
        }
        return full.subarray(offset, offset + length);
      }

      await cancelBody(res);
      if (res.status === 412) {
        throw preconditionError("HTTP range request");
      }
      throw new ParquetError(
        "io",
        `HTTP range request failed with status ${res.status} ${res.statusText}`,
      );
    } catch (err) {
      if (signal?.aborted) {
        throw abortError(signal);
      }
      throw normalizeSourceError(err);
    }
  }

  async function readSuffix(
    length: number,
    signal?: AbortSignal,
  ): Promise<SuffixReadResult> {
    throwIfAborted(signal);
    const reqLen = Math.max(1, Math.floor(length));

    // When file size is already known, issue a single explicit Range GET directly
    // instead of probing with suffix ranges or HEAD.
    if (knownByteLength !== undefined) {
      const tailLen = Math.min(knownByteLength, reqLen);
      const data =
        tailLen === 0
          ? new Uint8Array(0)
          : await readAt(knownByteLength - tailLen, tailLen, signal);
      return { fileSize: knownByteLength, data };
    }

    try {
      const init: RequestInit = {
        method: "GET",
        headers: buildHeaders(baseHeaders, `bytes=-${reqLen}`, activeIfMatch),
      };
      if (signal !== undefined) {
        init.signal = signal;
      }

      const res = await fetchFn(urlString, init);

      if (res.status === 206) {
        const range = parseSuffixContentRange(res.headers.get("content-range"));
        if (range !== null) {
          await verifyResponseETag(res);
          const data = new Uint8Array(await res.arrayBuffer());
          const expectedLen = range.end - range.start + 1;
          if (data.byteLength !== expectedLen) {
            throw new ParquetError(
              "eof",
              `Short HTTP suffix range response: Content-Range advertised ${expectedLen} bytes, got ${data.byteLength}`,
            );
          }

          return { fileSize: range.total, data };
        }

        await cancelBody(res);
      } else if (res.status === 200) {
        await verifyResponseETag(res);
        const full = new Uint8Array(await res.arrayBuffer());
        const start = Math.max(0, full.byteLength - reqLen);
        return {
          fileSize: full.byteLength,
          data: start === 0 ? full : full.subarray(start),
        };
      } else if (res.status === 416) {
        const totalFrom416 = parseTotalFrom416ContentRange(res.headers.get("content-range"));
        await cancelBody(res);

        if (totalFrom416 !== null) {
          const tailLen = Math.min(totalFrom416, reqLen);
          const data =
            tailLen === 0
              ? new Uint8Array(0)
              : await readAt(totalFrom416 - tailLen, tailLen, signal);
          return { fileSize: totalFrom416, data };
        }
      } else if (res.status === 501) {
        await cancelBody(res);
      } else {
        await cancelBody(res);
        if (res.status === 412) {
          throw preconditionError("HTTP suffix range request");
        }
        throw new ParquetError(
          "io",
          `HTTP suffix range request failed with status ${res.status} ${res.statusText}`,
        );
      }

      // Fallback to HEAD + explicit range when suffix ranges or Content-Range are unsupported.
      const headInit: RequestInit = {
        method: "HEAD",
        headers: buildHeaders(baseHeaders, undefined, activeIfMatch),
      };
      if (signal !== undefined) {
        headInit.signal = signal;
      }

      const headRes = await fetchFn(urlString, headInit);
      if (!headRes.ok) {
        await cancelBody(headRes);
        if (headRes.status === 412) {
          throw preconditionError("HTTP HEAD request");
        }
        throw new ParquetError(
          "io",
          `HTTP HEAD request failed with status ${headRes.status} ${headRes.statusText}`,
        );
      }

      await verifyResponseETag(headRes);
      const cl = parseContentLength(headRes.headers.get("content-length"));
      await cancelBody(headRes);
      if (cl === null) {
        throw new ParquetError(
          "io",
          "Server did not provide Content-Range or valid Content-Length",
        );
      }

      const tailLen = Math.min(cl, reqLen);
      const tail = tailLen === 0 ? new Uint8Array(0) : await readAt(cl - tailLen, tailLen, signal);
      return { fileSize: cl, data: tail };
    } catch (err) {
      if (signal?.aborted) {
        throw abortError(signal);
      }
      throw normalizeSourceError(err);
    }
  }

  return {
    byteLength: knownByteLength,
    hints,
    readAt,
    readSuffix,
  };
}

/**
 * Adapts a Blob, File or compatible sliceable buffer to range reads. Each request
 * reads the corresponding slice. The source also accepts objects whose `slice()`
 * returns a promise of bytes.
 */
export function createAsyncBufferSource(
  buffer: AsyncBufferInput,
  options?: AsyncBufferSourceOptions,
): AsyncBufferSource {
  const blobMode = isBlobLike(buffer);
  const byteLength = blobMode ? buffer.size : buffer.byteLength;
  if (!Number.isSafeInteger(byteLength) || byteLength < 0) {
    throw new ParquetError(
      "invalid-input",
      `AsyncBufferInput length must be a non-negative safe integer (got ${byteLength})`,
    );
  }

  async function readAt(
    offset: number,
    length: number,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    throwIfAborted(signal);
    if (length === 0) {
      return new Uint8Array(0);
    }

    try {
      const raw = await raceWithAbort(
        blobMode
          ? buffer.slice(offset, offset + length).arrayBuffer()
          : buffer.slice(offset, offset + length),
        signal,
      );

      const bytes = toUint8Array(raw);
      if (bytes.byteLength !== length) {
        throw new ParquetError(
          "eof",
          `AsyncBufferInput.slice(${offset}, ${offset + length}) returned ${bytes.byteLength} bytes`,
        );
      }

      return bytes;
    } catch (err) {
      if (signal?.aborted) {
        throw abortError(signal);
      }
      throw normalizeSourceError(err);
    }
  }

  async function readSuffix(
    length: number,
    signal?: AbortSignal,
  ): Promise<SuffixReadResult> {
    throwIfAborted(signal);
    const tailLen = Math.min(byteLength, Math.max(0, Math.floor(length)));
    const data =
      tailLen === 0 ? new Uint8Array(0) : await readAt(byteLength - tailLen, tailLen, signal);
    return { fileSize: byteLength, data };
  }

  return {
    byteLength,
    hints: options?.hints ?? "remote",
    readAt,
    readSuffix,
  };
}
