import {
  AbortMultipartUploadCommand,
  CompleteMultipartUploadCommand,
  CreateMultipartUploadCommand,
  PutObjectCommand,
  UploadPartCommand,
  type AbortMultipartUploadCommandInput,
  type CompleteMultipartUploadCommandInput,
  type CompletedPart,
  type CreateMultipartUploadCommandInput,
  type PutObjectCommandInput,
  type UploadPartCommandInput,
} from "@aws-sdk/client-s3";
import { ParquetError } from "@par1/core";
import { abortError, throwIfAborted } from "@par1/core/internal";
import { mapS3Error } from "./errors.js";
import type { S3PutResult, S3SinkOptions, S3WriteSink } from "./types.js";
import { resolveLocation } from "./uri.js";

/**
 * Default byte size for each non-final multipart upload part (10 MiB).
 *
 * Stays safely above S3's 5 MiB minimum part size while supporting single
 * objects up to roughly 100 GiB within S3's 10,000-part limit. Objects up to
 * this size upload in a single `PutObject` request on `close()`.
 */
export const DEFAULT_PART_SIZE: number = 10 * 1024 * 1024;

/** Default maximum number of multipart `UploadPart` requests kept in flight. */
export const DEFAULT_MAX_CONCURRENCY: number = 8;

const MAX_S3_PARTS = 10_000;

type SinkState = "buffering" | "uploading" | "completed" | "failed" | "aborted";

function makePutResult(etag: unknown, versionId: unknown): S3PutResult {
  const result: { etag?: string; versionId?: string } = {};
  if (typeof etag === "string" && etag.length > 0) {
    result.etag = etag;
  }
  if (typeof versionId === "string" && versionId.length > 0) {
    result.versionId = versionId;
  }

  return Object.freeze(result);
}

function concatChunks(chunks: readonly Uint8Array[], totalLength: number): Uint8Array {
  if (totalLength === 0) {
    return new Uint8Array(0);
  }
  if (chunks.length === 1 && chunks[0]!.byteLength === totalLength) {
    return chunks[0]!;
  }

  const out = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return out;
}

/**
 * Creates a streaming {@link S3WriteSink} backed by Amazon S3 or an
 * S3-compatible object store using an AWS SDK v3 `S3Client`.
 *
 * Construction performs no network I/O. Objects whose total encoded length is
 * at most `partSize` (default 10 MiB) stay buffered and upload in a single
 * `PutObject` request during `close()`. Once written bytes exceed `partSize`,
 * the sink initiates a multipart upload, emits exact `partSize` non-final
 * parts with up to `maxConcurrency` concurrent uploads, and completes the
 * upload on `close()`.
 *
 * If any upload fails or the writer is aborted, in-flight part requests are
 * cancelled and `abort()` discards the incomplete multipart upload via
 * `AbortMultipartUpload`. After `close()` succeeds, `sink.result` contains the
 * ETag and version ID returned by S3.
 *
 * @example
 * ```ts
 * import { S3Client } from "@aws-sdk/client-s3";
 * import { p } from "@par1/par1";
 * import { s3 } from "@par1/s3";
 *
 * const client = new S3Client({ region: "us-east-1" });
 * const events = p.schema({ id: p.int64(), city: p.string() });
 * const sink = s3.createSink({
 *   client,
 *   uri: "s3://my-bucket/events/2026.parquet",
 *   contentType: "application/vnd.apache.parquet",
 * });
 *
 * const stats = await p.writeParquet(sink, events, [
 *   { id: 1n, city: "Seoul" },
 *   { id: 2n, city: "Busan" },
 * ]);
 * console.log(stats.numRows, sink.result?.etag);
 * ```
 */
export function createSink(options: S3SinkOptions): S3WriteSink {
  if (typeof options !== "object" || options === null) {
    throw new ParquetError("invalid-input", "createSink requires an options object");
  }

  const { client } = options;
  if (typeof client !== "object" || client === null || typeof client.send !== "function") {
    throw new ParquetError(
      "invalid-input",
      "S3SinkOptions.client must be an S3Client-compatible object with a send() method",
    );
  }

  const { bucket, key } = resolveLocation(options);

  const partSize = options.partSize ?? DEFAULT_PART_SIZE;
  if (!Number.isSafeInteger(partSize) || partSize <= 0) {
    throw new ParquetError(
      "invalid-input",
      `S3SinkOptions.partSize must be a positive safe integer (got ${partSize})`,
    );
  }

  const maxConcurrency = options.maxConcurrency ?? DEFAULT_MAX_CONCURRENCY;
  if (!Number.isSafeInteger(maxConcurrency) || maxConcurrency <= 0) {
    throw new ParquetError(
      "invalid-input",
      `S3SinkOptions.maxConcurrency must be a positive safe integer (got ${maxConcurrency})`,
    );
  }

  const externalSignal = options.signal;
  const contentType = options.contentType;
  const cacheControl = options.cacheControl;
  const metadata = options.metadata !== undefined ? { ...options.metadata } : undefined;
  const storageClass = options.storageClass;
  const serverSideEncryption = options.serverSideEncryption;
  const sseKmsKeyId = options.sseKmsKeyId;
  const tagging = options.tagging;
  const expectedBucketOwner = options.expectedBucketOwner;
  const requestPayer = options.requestPayer;

  let state: SinkState = "buffering";
  let stagedChunks: Uint8Array[] = [];
  let stagedLen = 0;

  let uploadId: string | undefined;
  let nextPartNumber = 1;
  const completedParts: CompletedPart[] = [];
  const inFlight = new Set<Promise<void>>();

  let hasUploadError = false;
  let firstUploadError: unknown;
  let putResult: S3PutResult | null = null;
  let abortRequested = false;

  // Tracks an in-flight CreateMultipartUpload, PutObject, or CompleteMultipartUpload
  // request so abort() can cancel and await it before deciding whether to call
  // AbortMultipartUpload.
  let pendingLifecycleOp: Promise<void> | null = null;
  let pendingAbort: Promise<void> | null = null;

  // Serializes overlapping write()/close() calls from direct sink callers while
  // letting abort() cancel in-flight requests immediately without queuing.
  let opQueue: Promise<void> = Promise.resolve();

  function enqueueOp(fn: () => Promise<void>): Promise<void> {
    const run = opQueue.then(fn);
    opQueue = run.catch(() => {});
    return run;
  }

  function currentState(): SinkState {
    return state;
  }

  async function runLifecycleOp(fn: () => Promise<void>): Promise<{ failed: boolean; error: unknown }> {
    let failed = false;
    let error: unknown;
    let settled = false;
    let ref: Promise<void> | undefined;

    const op = (async () => {
      try {
        await fn();
      } catch (err) {
        failed = true;
        error = err;
      } finally {
        settled = true;
        if (ref !== undefined && pendingLifecycleOp === ref) {
          pendingLifecycleOp = null;
        }
      }
    })();

    if (!settled) {
      ref = op;
      pendingLifecycleOp = op;
    }

    await op;
    return { failed, error };
  }

  const uploadController = new AbortController();
  const onExternalAbort = (): void => {
    uploadController.abort(externalSignal?.reason);
  };

  let externalSignalAttached = false;
  if (externalSignal !== undefined) {
    if (externalSignal.aborted) {
      uploadController.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      externalSignalAttached = true;
    }
  }

  function detachExternalSignal(): void {
    if (externalSignalAttached && externalSignal !== undefined) {
      externalSignal.removeEventListener("abort", onExternalAbort);
      externalSignalAttached = false;
    }
  }

  function recordFailure(err: unknown): void {
    if (!hasUploadError) {
      hasUploadError = true;
      firstUploadError = err;
    }
    if (!uploadController.signal.aborted) {
      uploadController.abort(err);
    }
  }

  function applyCommonCreateFields<
    T extends PutObjectCommandInput | CreateMultipartUploadCommandInput,
  >(input: T): T {
    if (contentType !== undefined) input.ContentType = contentType;
    if (cacheControl !== undefined) input.CacheControl = cacheControl;
    if (metadata !== undefined) input.Metadata = metadata;
    if (storageClass !== undefined) input.StorageClass = storageClass;
    if (serverSideEncryption !== undefined) input.ServerSideEncryption = serverSideEncryption;
    if (sseKmsKeyId !== undefined) input.SSEKMSKeyId = sseKmsKeyId;
    if (tagging !== undefined) input.Tagging = tagging;
    if (expectedBucketOwner !== undefined) input.ExpectedBucketOwner = expectedBucketOwner;
    if (requestPayer !== undefined) input.RequestPayer = requestPayer;

    return input;
  }

  function takeStagedBytes(count: number): Uint8Array {
    if (count === 0) {
      return new Uint8Array(0);
    }

    if (stagedChunks.length > 0 && stagedChunks[0]!.byteLength === count) {
      const head = stagedChunks.shift()!;
      stagedLen -= count;
      return head;
    }

    if (stagedChunks.length > 0 && stagedChunks[0]!.byteLength > count) {
      const head = stagedChunks[0]!;
      stagedChunks[0] = head.subarray(count);
      stagedLen -= count;
      return head.subarray(0, count);
    }

    const out = new Uint8Array(count);
    let written = 0;

    while (written < count) {
      const head = stagedChunks[0]!;
      const needed = count - written;
      if (head.byteLength <= needed) {
        out.set(head, written);
        written += head.byteLength;
        stagedChunks.shift();
      } else {
        out.set(head.subarray(0, needed), written);
        stagedChunks[0] = head.subarray(needed);
        written += needed;
      }
    }

    stagedLen -= count;
    return out;
  }

  async function settleInFlight(): Promise<void> {
    if (inFlight.size > 0) {
      await Promise.allSettled(Array.from(inFlight));
    }
  }

  async function failAndThrow(err: unknown): Promise<never> {
    recordFailure(err);
    stagedChunks = [];
    stagedLen = 0;
    if (state !== "aborted" && state !== "completed") {
      state = "failed";
    }

    await settleInFlight();
    throw mapS3Error(firstUploadError, externalSignal);
  }

  function ensureWritable(): void {
    if (abortRequested || state === "aborted") {
      throw new ParquetError("aborted", "S3 write sink has been aborted");
    }
    if (state === "completed") {
      throw new ParquetError("invalid-input", "S3 write sink is already closed");
    }
    if (state === "failed") {
      throw mapS3Error(firstUploadError ?? new Error("S3 write sink failed"), externalSignal);
    }

    throwIfAborted(externalSignal);
  }

  async function startMultipartUpload(): Promise<void> {
    const input = applyCommonCreateFields<CreateMultipartUploadCommandInput>({
      Bucket: bucket,
      Key: key,
    });

    const outcome = await runLifecycleOp(async () => {
      const res = await client.send(new CreateMultipartUploadCommand(input), {
        abortSignal: uploadController.signal,
      });

      const id: unknown = res?.UploadId;
      if (typeof id !== "string" || id.length === 0) {
        throw new ParquetError("io", "S3 CreateMultipartUpload response omitted UploadId");
      }

      uploadId = id;
      if (!abortRequested && currentState() === "buffering") {
        state = "uploading";
      }
    });

    if (outcome.failed) {
      await failAndThrow(outcome.error);
    }
    if (abortRequested || currentState() === "aborted") {
      throw new ParquetError("aborted", "S3 write sink has been aborted");
    }
    if (externalSignal?.aborted) {
      await failAndThrow(abortError(externalSignal));
    }
  }

  function schedulePartUpload(body: Uint8Array): void {
    if (nextPartNumber > MAX_S3_PARTS) {
      throw new ParquetError(
        "invalid-input",
        `S3 multipart upload exceeded the ${MAX_S3_PARTS}-part limit; increase S3SinkOptions.partSize`,
      );
    }

    const partNumber = nextPartNumber;
    nextPartNumber += 1;

    const input: UploadPartCommandInput = {
      Bucket: bucket,
      Key: key,
      UploadId: uploadId,
      PartNumber: partNumber,
      Body: body,
    };
    if (expectedBucketOwner !== undefined) input.ExpectedBucketOwner = expectedBucketOwner;
    if (requestPayer !== undefined) input.RequestPayer = requestPayer;

    let settled = false;
    let ref: Promise<void> | undefined;

    const tracked = (async () => {
      try {
        const res = await client.send(new UploadPartCommand(input), {
          abortSignal: uploadController.signal,
        });

        const etag: unknown = res?.ETag;
        if (typeof etag !== "string" || etag.length === 0) {
          throw new ParquetError("io", `S3 UploadPart ${partNumber} response omitted ETag`);
        }

        completedParts.push({ PartNumber: partNumber, ETag: etag });
      } catch (err) {
        recordFailure(err);
      } finally {
        settled = true;
        if (ref !== undefined) {
          inFlight.delete(ref);
        }
      }
    })();

    if (!settled) {
      ref = tracked;
      inFlight.add(tracked);
    }
  }

  async function waitForConcurrencySlot(): Promise<void> {
    while (inFlight.size >= maxConcurrency) {
      await Promise.race(inFlight);

      if (hasUploadError) {
        await failAndThrow(firstUploadError);
      }
      if (abortRequested || state === "aborted") {
        throw new ParquetError("aborted", "S3 write sink has been aborted");
      }
      if (externalSignal?.aborted) {
        await failAndThrow(abortError(externalSignal));
      }
    }
  }

  async function writeInternal(chunk: Uint8Array): Promise<void> {
    ensureWritable();
    if (hasUploadError) {
      await failAndThrow(firstUploadError);
    }
    if (chunk.byteLength === 0) {
      return;
    }

    // Copy caller bytes so reuse of the chunk buffer after write() returns
    // cannot corrupt staged or in-flight part uploads.
    stagedChunks.push(chunk.slice());
    stagedLen += chunk.byteLength;

    if (state === "buffering") {
      if (stagedLen <= partSize) {
        return;
      }
      await startMultipartUpload();
    }

    while (stagedLen >= partSize) {
      if (hasUploadError) {
        await failAndThrow(firstUploadError);
      }
      if (abortRequested || state === "aborted") {
        throw new ParquetError("aborted", "S3 write sink has been aborted");
      }
      if (externalSignal?.aborted) {
        await failAndThrow(abortError(externalSignal));
      }

      await waitForConcurrencySlot();
      const partData = takeStagedBytes(partSize);
      try {
        schedulePartUpload(partData);
      } catch (err) {
        await failAndThrow(err);
      }
    }
  }

  async function closeInternal(): Promise<void> {
    if (state === "completed") {
      return;
    }
    if (abortRequested || state === "aborted") {
      throw new ParquetError("aborted", "Cannot close an aborted S3 write sink");
    }
    if (state === "failed") {
      throw mapS3Error(firstUploadError ?? new Error("S3 write sink failed"), externalSignal);
    }
    if (externalSignal?.aborted) {
      await failAndThrow(abortError(externalSignal));
    }

    if (state === "buffering") {
      const body = concatChunks(stagedChunks, stagedLen);
      stagedChunks = [];
      stagedLen = 0;

      const input = applyCommonCreateFields<PutObjectCommandInput>({
        Bucket: bucket,
        Key: key,
        Body: body,
      });

      const outcome = await runLifecycleOp(async () => {
        const res = await client.send(new PutObjectCommand(input), {
          abortSignal: uploadController.signal,
        });

        putResult = makePutResult(res?.ETag, res?.VersionId);
        state = "completed";
        detachExternalSignal();
      });

      if (outcome.failed) {
        await failAndThrow(outcome.error);
      }
      return;
    }

    // Uploading state: flush any trailing partial part, await all parts, then complete.
    if (hasUploadError) {
      await failAndThrow(firstUploadError);
    }

    if (stagedLen > 0) {
      await waitForConcurrencySlot();
      const tail = takeStagedBytes(stagedLen);
      try {
        schedulePartUpload(tail);
      } catch (err) {
        await failAndThrow(err);
      }
    }

    await settleInFlight();

    if (hasUploadError) {
      await failAndThrow(firstUploadError);
    }
    if (abortRequested || currentState() === "aborted") {
      throw new ParquetError("aborted", "S3 write sink has been aborted");
    }
    if (externalSignal?.aborted) {
      await failAndThrow(abortError(externalSignal));
    }

    completedParts.sort((a, b) => (a.PartNumber ?? 0) - (b.PartNumber ?? 0));

    const completeInput: CompleteMultipartUploadCommandInput = {
      Bucket: bucket,
      Key: key,
      UploadId: uploadId,
      MultipartUpload: { Parts: completedParts },
    };
    if (expectedBucketOwner !== undefined) {
      completeInput.ExpectedBucketOwner = expectedBucketOwner;
    }
    if (requestPayer !== undefined) {
      completeInput.RequestPayer = requestPayer;
    }

    const outcome = await runLifecycleOp(async () => {
      const res = await client.send(new CompleteMultipartUploadCommand(completeInput), {
        abortSignal: uploadController.signal,
      });

      putResult = makePutResult(res?.ETag, res?.VersionId);
      uploadId = undefined;
      state = "completed";
      detachExternalSignal();
    });

    if (outcome.failed) {
      await failAndThrow(outcome.error);
    }
  }

  async function abort(reason?: unknown): Promise<void> {
    if (currentState() === "completed" || currentState() === "aborted") {
      return;
    }
    if (pendingAbort !== null) {
      return await pendingAbort;
    }

    const run = (async () => {
      abortRequested = true;
      stagedChunks = [];
      stagedLen = 0;
      detachExternalSignal();
      if (!uploadController.signal.aborted) {
        uploadController.abort(reason);
      }

      if (pendingLifecycleOp !== null) {
        await pendingLifecycleOp;
      }
      await settleInFlight();

      // If CompleteMultipartUpload or PutObject finished before noticing abort,
      // the object is already committed and there is no multipart upload left.
      if (currentState() === "completed") {
        return;
      }

      if (uploadId !== undefined) {
        const abortInput: AbortMultipartUploadCommandInput = {
          Bucket: bucket,
          Key: key,
          UploadId: uploadId,
        };
        if (expectedBucketOwner !== undefined) {
          abortInput.ExpectedBucketOwner = expectedBucketOwner;
        }
        if (requestPayer !== undefined) {
          abortInput.RequestPayer = requestPayer;
        }

        try {
          // Do not forward the already-aborted signal to cleanup so S3 can
          // discard staged parts even after user cancellation.
          await client.send(new AbortMultipartUploadCommand(abortInput));
          uploadId = undefined;
          state = "aborted";
        } catch (err) {
          recordFailure(err);
          state = "failed";
          throw mapS3Error(err);
        }
      } else {
        state = "aborted";
      }
    })();

    pendingAbort = run;
    try {
      await run;
    } finally {
      if (pendingAbort === run) {
        pendingAbort = null;
      }
    }
  }

  function write(chunk: Uint8Array): Promise<void> {
    return enqueueOp(() => writeInternal(chunk));
  }

  function close(): Promise<void> {
    return enqueueOp(() => closeInternal());
  }

  return {
    get result(): S3PutResult | null {
      return putResult;
    },

    write,
    close,
    abort,
  };
}
