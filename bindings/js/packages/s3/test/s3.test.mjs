import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  AbortMultipartUploadCommand,
  CompleteMultipartUploadCommand,
  CreateMultipartUploadCommand,
  GetObjectCommand,
  HeadObjectCommand,
  PutObjectCommand,
  UploadPartCommand,
} from "@aws-sdk/client-s3";
import {
  ParquetError,
  p,
  readMetadata,
  readParquetRows,
  withParquetWriter,
  writeParquet,
  writeParquetToBufferSync,
} from "@par1/par1";
import {
  DEFAULT_MAX_CONCURRENCY,
  DEFAULT_PART_SIZE,
  createSink,
  createSource,
  parseUri,
  s3,
} from "../dist/index.js";

function makeSdkBody(bytes) {
  return {
    async transformToByteArray() {
      return bytes.slice();
    },
  };
}

function makeS3Error(name, message, httpStatusCode, extra = {}) {
  const err = new Error(message);
  err.name = name;
  err.$metadata = { httpStatusCode };
  Object.assign(err, extra);
  return err;
}

/**
 * In-memory S3 mock implementing the exact AWS SDK v3 command classes used by
 * `@par1/s3`, with fault injection and call logging.
 */
function createMockS3(hooks = {}) {
  /** @type {Map<string, { data: Uint8Array, etag: string, versionId: string, meta: Record<string, unknown> }>} */
  const objects = new Map();
  /** @type {Map<string, { bucket: string, key: string, meta: Record<string, unknown>, parts: Map<number, { etag: string, data: Uint8Array }> }>} */
  const uploads = new Map();
  const calls = [];
  let versionSeq = 1;
  let uploadSeq = 1;

  function objKey(bucket, key) {
    return `${bucket}/${key}`;
  }

  function putFixture(bucket, key, data, opts = {}) {
    const etag = opts.etag ?? `"etag-${versionSeq}"`;
    const versionId = opts.versionId ?? `v-${versionSeq}`;
    versionSeq += 1;
    objects.set(objKey(bucket, key), {
      data: data.slice(),
      etag,
      versionId,
      meta: opts.meta ?? {},
    });
    return { etag, versionId };
  }

  function getStored(bucket, key) {
    return objects.get(objKey(bucket, key));
  }

  const client = {
    async send(command, options) {
      calls.push({ command, options });
      if (options?.abortSignal?.aborted) {
        const err = new Error("Request aborted");
        err.name = "AbortError";
        throw err;
      }

      if (typeof hooks.beforeSend === "function") {
        const override = await hooks.beforeSend(command, options, { objects, uploads, calls });
        if (override !== undefined) {
          return override;
        }
      }

      if (command instanceof HeadObjectCommand) {
        const { Bucket, Key, IfMatch, VersionId } = command.input;
        const entry = objects.get(objKey(Bucket, Key));
        if (!entry) {
          throw makeS3Error("NotFound", `No such key ${Key}`, 404);
        }
        if (VersionId !== undefined && entry.versionId !== VersionId) {
          throw makeS3Error("NoSuchVersion", `Wrong version ${VersionId}`, 404);
        }
        if (IfMatch !== undefined && entry.etag !== IfMatch) {
          throw makeS3Error("PreconditionFailed", "ETag mismatch", 412);
        }

        return {
          $metadata: { httpStatusCode: 200 },
          ContentLength: entry.data.byteLength,
          ETag: entry.etag,
          VersionId: entry.versionId,
        };
      }

      if (command instanceof GetObjectCommand) {
        const { Bucket, Key, Range, IfMatch, VersionId } = command.input;
        const entry = objects.get(objKey(Bucket, Key));
        if (!entry) {
          throw makeS3Error("NoSuchKey", `No such key ${Key}`, 404);
        }
        if (VersionId !== undefined && entry.versionId !== VersionId) {
          throw makeS3Error("NoSuchVersion", `Wrong version ${VersionId}`, 404);
        }
        if (IfMatch !== undefined && entry.etag !== IfMatch) {
          throw makeS3Error("PreconditionFailed", "ETag mismatch", 412);
        }

        const total = entry.data.byteLength;
        if (!Range) {
          return {
            $metadata: { httpStatusCode: 200 },
            ContentLength: total,
            ETag: entry.etag,
            VersionId: entry.versionId,
            Body: makeSdkBody(entry.data),
          };
        }

        const suffixMatch = /^bytes=-(\d+)$/.exec(Range);
        if (suffixMatch) {
          if (total === 0) {
            throw makeS3Error("InvalidRange", "Empty object", 416, {
              ContentRange: "bytes */0",
            });
          }

          const reqLen = Number(suffixMatch[1]);
          const start = Math.max(0, total - reqLen);
          const slice = entry.data.subarray(start, total);
          return {
            $metadata: { httpStatusCode: 206 },
            ContentLength: slice.byteLength,
            ContentRange: `bytes ${start}-${total - 1}/${total}`,
            ETag: entry.etag,
            VersionId: entry.versionId,
            Body: makeSdkBody(slice),
          };
        }

        const boundedMatch = /^bytes=(\d+)-(\d+)$/.exec(Range);
        if (boundedMatch) {
          const start = Number(boundedMatch[1]);
          const requestedEnd = Number(boundedMatch[2]);
          if (start >= total || start > requestedEnd) {
            throw makeS3Error("InvalidRange", "Range out of bounds", 416, {
              ContentRange: `bytes */${total}`,
            });
          }

          const end = Math.min(requestedEnd, total - 1);
          const slice = entry.data.subarray(start, end + 1);
          return {
            $metadata: { httpStatusCode: 206 },
            ContentLength: slice.byteLength,
            ContentRange: `bytes ${start}-${end}/${total}`,
            ETag: entry.etag,
            VersionId: entry.versionId,
            Body: makeSdkBody(slice),
          };
        }

        throw makeS3Error("InvalidRange", `Unsupported range ${Range}`, 416);
      }

      if (command instanceof PutObjectCommand) {
        const { Bucket, Key, Body, ...rest } = command.input;
        const bytes = Body instanceof Uint8Array ? Body.slice() : new Uint8Array(0);
        const res = putFixture(Bucket, Key, bytes, { meta: rest });
        return {
          $metadata: { httpStatusCode: 200 },
          ETag: res.etag,
          VersionId: res.versionId,
        };
      }

      if (command instanceof CreateMultipartUploadCommand) {
        const { Bucket, Key, ...rest } = command.input;
        const id = `upload-${uploadSeq++}`;
        uploads.set(id, { bucket: Bucket, key: Key, meta: rest, parts: new Map() });
        return {
          $metadata: { httpStatusCode: 200 },
          UploadId: id,
        };
      }

      if (command instanceof UploadPartCommand) {
        const { UploadId, PartNumber, Body } = command.input;
        const active = uploads.get(UploadId);
        if (!active) {
          throw makeS3Error("NoSuchUpload", `Unknown upload ${UploadId}`, 404);
        }

        const bytes = Body instanceof Uint8Array ? Body.slice() : new Uint8Array(0);
        const partEtag = `"part-${PartNumber}-${bytes.byteLength}"`;
        active.parts.set(PartNumber, { etag: partEtag, data: bytes });
        return {
          $metadata: { httpStatusCode: 200 },
          ETag: partEtag,
        };
      }

      if (command instanceof CompleteMultipartUploadCommand) {
        const { Bucket, Key, UploadId, MultipartUpload } = command.input;
        const active = uploads.get(UploadId);
        if (!active) {
          throw makeS3Error("NoSuchUpload", `Unknown upload ${UploadId}`, 404);
        }

        const partsList = MultipartUpload?.Parts ?? [];
        assert.ok(partsList.length > 0, "CompleteMultipartUpload requires at least one part");
        let prevPartNum = 0;
        let total = 0;
        const buffers = [];

        for (const item of partsList) {
          assert.ok(
            item.PartNumber > prevPartNum,
            `Parts must be strictly ascending (got ${item.PartNumber} after ${prevPartNum})`,
          );
          prevPartNum = item.PartNumber;

          const stored = active.parts.get(item.PartNumber);
          assert.ok(stored, `Missing uploaded part ${item.PartNumber}`);
          assert.equal(stored.etag, item.ETag, `ETag mismatch for part ${item.PartNumber}`);
          buffers.push(stored.data);
          total += stored.data.byteLength;
        }

        const assembled = new Uint8Array(total);
        let pos = 0;
        for (const buf of buffers) {
          assembled.set(buf, pos);
          pos += buf.byteLength;
        }

        uploads.delete(UploadId);
        const res = putFixture(Bucket, Key, assembled, {
          etag: `"mpu-${versionSeq}-${partsList.length}"`,
          meta: active.meta,
        });
        return {
          $metadata: { httpStatusCode: 200 },
          ETag: res.etag,
          VersionId: res.versionId,
        };
      }

      if (command instanceof AbortMultipartUploadCommand) {
        const { UploadId } = command.input;
        uploads.delete(UploadId);
        return { $metadata: { httpStatusCode: 204 } };
      }

      throw new Error(`Unexpected command: ${command?.constructor?.name}`);
    },
  };

  return { client, objects, uploads, calls, putFixture, getStored };
}

describe("@par1/s3", () => {
  it("parses valid s3:// URIs and rejects malformed inputs", () => {
    assert.strictEqual(s3.createSource, createSource);
    assert.strictEqual(s3.createSink, createSink);
    assert.strictEqual(s3.parseUri, parseUri);
    assert.equal("s3" in s3, false);
    assert.deepEqual(s3.parseUri("s3://my-bucket/events/2026.parquet"), {
      bucket: "my-bucket",
      key: "events/2026.parquet",
    });
    assert.deepEqual(s3.parseUri("S3://my.bucket/dt=2026-12-21/part+0.parquet"), {
      bucket: "my.bucket",
      key: "dt=2026-12-21/part+0.parquet",
    });
    // Hive/Spark escaped partitions (%3A), literal %, and dot segments stay verbatim.
    assert.deepEqual(
      s3.parseUri("s3://my-bucket/t/ts=2024-01-01 00%3A00%3A00/part-0.parquet"),
      {
        bucket: "my-bucket",
        key: "t/ts=2024-01-01 00%3A00%3A00/part-0.parquet",
      },
    );
    assert.deepEqual(s3.parseUri("s3://my-bucket/sale=50%/data.parquet"), {
      bucket: "my-bucket",
      key: "sale=50%/data.parquet",
    });
    assert.deepEqual(s3.parseUri("s3://my-bucket/logs/./events.parquet"), {
      bucket: "my-bucket",
      key: "logs/./events.parquet",
    });
    assert.deepEqual(s3.parseUri("s3://my-bucket/a/../events.parquet"), {
      bucket: "my-bucket",
      key: "a/../events.parquet",
    });

    for (const bad of [
      "https://my-bucket/file.parquet",
      "s3://my-bucket",
      "s3://my-bucket/",
      "s3:///key.parquet",
      "s3://my-bucket/file.parquet?versionId=1",
      "s3://my-bucket/file.parquet#frag",
      "s3://user@my-bucket/file.parquet",
      "s3://my-bucket:9000/file.parquet",
      "s3://bad bucket/file.parquet",
      new URL("s3://my-bucket/file.parquet"),
      new URL("https://example.com/file.parquet"),
    ]) {
      assert.throws(
        () => s3.parseUri(bad),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `Expected invalid-input for ${String(bad)}`,
      );
    }
  });

  it("preserves verbatim Hive/Spark percent-encoded keys in S3 commands", async () => {
    const mock = createMockS3();
    const schema = p.schema({ id: p.int32() });
    const uri = "s3://my-bucket/t/ts=2024-01-01 00%3A00%3A00/part-0.parquet";
    const expectedKey = "t/ts=2024-01-01 00%3A00%3A00/part-0.parquet";

    const sink = s3.createSink({ client: mock.client, uri });
    await writeParquet(sink, schema, [{ id: 7 }]);

    const putKeys = mock.calls
      .filter((c) => c.command instanceof PutObjectCommand)
      .map((c) => c.command.input.Key);
    assert.deepEqual(putKeys, [expectedKey]);
    assert.deepEqual(
      await readParquetRows(s3.createSource({ client: mock.client, uri })),
      [{ id: 7 }],
    );

    const getKeys = mock.calls
      .filter((c) => c.command instanceof GetObjectCommand)
      .map((c) => c.command.input.Key);
    assert.ok(getKeys.length > 0 && getKeys.every((k) => k === expectedKey));
  });

  it("validates s3.createSource and s3.createSink options upfront without I/O", () => {
    const { client, calls } = createMockS3();
    assert.equal(DEFAULT_PART_SIZE, 10 * 1024 * 1024);
    assert.equal(DEFAULT_MAX_CONCURRENCY, 8);

    const invalidSourceCases = [
      null,
      { client: null, bucket: "b", key: "k" },
      { client, uri: "s3://b/k", bucket: "b", key: "k" },
      { client, bucket: "", key: "k" },
      { client, bucket: "a/b", key: "k" },
      { client, bucket: "b", key: "" },
      { client, bucket: "b", key: "k", byteLength: -1 },
      { client, bucket: "b", key: "k", byteLength: 1.5 },
      { client, bucket: "b", key: "k", ifMatch: "" },
      { client, bucket: "b", key: "k", versionId: "" },
    ];

    for (const opts of invalidSourceCases) {
      assert.throws(
        () => s3.createSource(opts),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    const invalidSinkCases = [
      null,
      { client: {}, bucket: "b", key: "k" },
      { client, uri: "s3://b/k", bucket: "b", key: "k" },
      { client, bucket: "b", key: "k", partSize: 0 },
      { client, bucket: "b", key: "k", partSize: -10 },
      { client, bucket: "b", key: "k", maxConcurrency: 0 },
      { client, bucket: "b", key: "k", maxConcurrency: 2.5 },
    ];

    for (const opts of invalidSinkCases) {
      assert.throws(
        () => s3.createSink(opts),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    assert.equal(calls.length, 0);
  });

  it("reads Parquet files over S3 via suffix range, projection, filter, and known byteLength", async () => {
    const schema = p.schema({
      id: p.int64(),
      city: p.string().nullable(),
      score: p.float64(),
    });
    const rows = Array.from({ length: 120 }, (_, i) => ({
      id: BigInt(i + 1),
      city: i % 3 === 0 ? null : i % 2 === 0 ? "Seoul" : "Busan",
      score: i * 1.5,
    }));

    const parquetBytes = writeParquetToBufferSync(schema, rows, {
      compression: "zstd",
      maxRowGroupRows: 40,
    });

    const mock = createMockS3();
    mock.putFixture("analytics", "events/2026.parquet", parquetBytes);

    const source = s3.createSource({
      client: mock.client,
      uri: "s3://analytics/events/2026.parquet",
      expectedBucketOwner: "123456789012",
      requestPayer: "requester",
    });

    const meta = await readMetadata(source);
    assert.equal(meta.numRows, 120);
    assert.equal(meta.numRowGroups, 3);
    assert.equal(
      mock.calls.filter((c) => c.command instanceof HeadObjectCommand).length,
      0,
      "Suffix range should open metadata without a separate HeadObject request",
    );
    assert.equal(mock.calls[0].command.input.ExpectedBucketOwner, "123456789012");
    assert.equal(mock.calls[0].command.input.RequestPayer, "requester");

    const filtered = await readParquetRows(source, {
      requestedSchema: schema,
      filter: p.and(p.col("city").eq("Seoul"), p.col("score").ge(100)),
    });
    const expected = rows.filter((r) => r.city === "Seoul" && r.score >= 100);
    assert.deepEqual(filtered, expected);

    // Known byteLength should issue bounded range GETs without bytes=-N suffix probes.
    const callsBefore = mock.calls.length;
    const knownSource = s3.createSource({
      client: mock.client,
      bucket: "analytics",
      key: "events/2026.parquet",
      byteLength: parquetBytes.byteLength,
    });

    const knownMeta = await readMetadata(knownSource);
    assert.equal(knownMeta.numRows, 120);

    const knownCalls = mock.calls.slice(callsBefore);
    assert.ok(knownCalls.length > 0);
    for (const c of knownCalls) {
      assert.ok(c.command instanceof GetObjectCommand);
      assert.match(c.command.input.Range, /^bytes=\d+-\d+$/);
    }

    // Out-of-bounds readAt with known byteLength fails locally with eof.
    const callsBeforeEof = mock.calls.length;
    await assert.rejects(
      () => knownSource.readAt(parquetBytes.byteLength, 1),
      (err) => err instanceof ParquetError && err.code === "eof",
    );
    assert.equal(mock.calls.length, callsBeforeEof);
  });

  it("handles S3 suffix fallbacks, body variants, ETag pinning, and error mapping", async () => {
    const schema = p.schema({ id: p.int32(), name: p.string() });
    const bytes = writeParquetToBufferSync(schema, [
      { id: 1, name: "alpha" },
      { id: 2, name: "beta" },
    ]);

    // 1. 501 NotImplemented on suffix -> falls back to HeadObject + bounded range.
    const mock501 = createMockS3({
      beforeSend(cmd) {
        if (cmd instanceof GetObjectCommand && cmd.input.Range?.startsWith("bytes=-")) {
          throw makeS3Error("NotImplemented", "Suffix ranges unsupported", 501);
        }
      },
    });

    mock501.putFixture("b", "k.parquet", bytes);
    const rows501 = await readParquetRows(
      s3.createSource({ client: mock501.client, bucket: "b", key: "k.parquet" }),
      { requestedSchema: schema },
    );
    assert.deepEqual(rows501, [
      { id: 1, name: "alpha" },
      { id: 2, name: "beta" },
    ]);
    assert.ok(mock501.calls.some((c) => c.command instanceof HeadObjectCommand));

    // 2. 416 with Content-Range: bytes */total resolves total without HeadObject.
    const mock416 = createMockS3({
      beforeSend(cmd) {
        if (cmd instanceof GetObjectCommand && cmd.input.Range?.startsWith("bytes=-")) {
          throw makeS3Error("InvalidRange", "Suffix rejected", 416, {
            ContentRange: `bytes */${bytes.byteLength}`,
          });
        }
      },
    });

    mock416.putFixture("b", "k.parquet", bytes);
    const meta416 = await readMetadata(
      s3.createSource({ client: mock416.client, bucket: "b", key: "k.parquet" }),
    );
    assert.equal(meta416.numRows, 2);
    assert.equal(mock416.calls.filter((c) => c.command instanceof HeadObjectCommand).length, 0);

    // 3. Server ignoring Range and returning 200 full body + AsyncIterable stream body.
    const mock200 = createMockS3({
      beforeSend(cmd) {
        if (cmd instanceof GetObjectCommand) {
          async function* streamChunks() {
            const mid = Math.floor(bytes.byteLength / 2);
            yield bytes.subarray(0, mid);
            yield bytes.subarray(mid);
          }
          return {
            $metadata: { httpStatusCode: 200 },
            ETag: '"etag-200"',
            Body: streamChunks(),
          };
        }
      },
    });

    mock200.putFixture("b", "k.parquet", bytes);
    const rows200 = await readParquetRows(
      s3.createSource({ client: mock200.client, bucket: "b", key: "k.parquet" }),
      { requestedSchema: schema },
    );
    assert.equal(rows200.length, 2);

    // 4. pinETag defaults to true, capturing ETag on first response and detecting overwrite (412).
    const mockPin = createMockS3();
    mockPin.putFixture("b", "mutating.parquet", bytes, { etag: '"v1"' });
    const pinnedSource = s3.createSource({
      client: mockPin.client,
      bucket: "b",
      key: "mutating.parquet",
    });

    const suffix = await pinnedSource.readSuffix(16);
    assert.equal(suffix.fileSize, bytes.byteLength);

    // Overwrite object with a new ETag before subsequent readAt.
    mockPin.putFixture("b", "mutating.parquet", bytes, { etag: '"v2"' });
    await assert.rejects(
      () => pinnedSource.readAt(0, 4),
      (err) =>
        err instanceof ParquetError &&
        err.code === "io" &&
        err.cause?.name === "PreconditionFailed",
    );

    // Explicit pinETag: false opts out of automatic If-Match pinning.
    const unpinnedSource = s3.createSource({
      client: mockPin.client,
      bucket: "b",
      key: "mutating.parquet",
      pinETag: false,
    });
    await unpinnedSource.readSuffix(16);
    mockPin.putFixture("b", "mutating.parquet", bytes, { etag: '"v3"' });
    const afterOverwrite = await unpinnedSource.readAt(0, 4);
    assert.equal(afterOverwrite.byteLength, 4);

    // 5. ETag mismatch on an S3 server that ignores If-Match closes the response body stream.
    let s3MismatchDestroyed = 0;
    let s3MismatchSeq = 0;
    const mismatchClient = {
      async send(command) {
        assert.ok(command instanceof GetObjectCommand);
        s3MismatchSeq += 1;
        const etag = s3MismatchSeq === 1 ? '"v1"' : '"v2"';
        const body = {
          destroy() {
            s3MismatchDestroyed += 1;
          },
          async transformToByteArray() {
            return bytes.subarray(0, 4);
          },
        };
        return {
          ETag: etag,
          ContentRange: `bytes 0-3/${bytes.byteLength}`,
          $metadata: { httpStatusCode: 206 },
          Body: body,
        };
      },
    };

    const mismatchSource = s3.createSource({
      client: mismatchClient,
      bucket: "b",
      key: "mutating.parquet",
      byteLength: bytes.byteLength,
    });

    await mismatchSource.readAt(0, 4);
    await assert.rejects(
      () => mismatchSource.readAt(0, 4),
      (err) =>
        err instanceof ParquetError &&
        err.code === "io" &&
        /ETag changed/.test(err.message) &&
        /pinETag: false/.test(err.message),
    );
    assert.equal(s3MismatchDestroyed, 1, "Mismatched S3 response body must be destroyed");

    // 6. Missing key maps to io with original NoSuchKey preserved in cause; abort maps to aborted.
    const missingSource = s3.createSource({ client: mockPin.client, bucket: "b", key: "missing" });
    await assert.rejects(
      () => missingSource.readAt(0, 4),
      (err) => err instanceof ParquetError && err.code === "io" && err.cause?.name === "NoSuchKey",
    );

    const ac = new AbortController();
    ac.abort(new Error("stop now"));
    await assert.rejects(
      () => missingSource.readAt(0, 4, ac.signal),
      (err) => err instanceof ParquetError && err.code === "aborted" && err.message === "stop now",
    );

    // 6. readSuffix(0) uses HeadObject instead of sending bytes=-0.
    const mockZero = createMockS3();
    mockZero.putFixture("b", "zero.parquet", bytes);
    const zeroSrc = s3.createSource({ client: mockZero.client, bucket: "b", key: "zero.parquet" });
    const zeroRes = await zeroSrc.readSuffix(0);
    assert.equal(zeroRes.fileSize, bytes.byteLength);
    assert.equal(zeroRes.data.byteLength, 0);
    assert.equal(mockZero.calls.length, 1);
    assert.ok(mockZero.calls[0].command instanceof HeadObjectCommand);
  });

  it("uploads small Parquet files with a single PutObjectCommand and forwards object headers", async () => {
    const schema = p.schema({ id: p.int64(), label: p.string() });
    const rows = [
      { id: 1n, label: "one" },
      { id: 2n, label: "two" },
    ];

    const mock = createMockS3();
    const metadata = { pipeline: "nightly" };
    const sink = s3.createSink({
      client: mock.client,
      uri: "s3://lake/small/events.parquet",
      contentType: "application/vnd.apache.parquet",
      cacheControl: "max-age=3600",
      metadata,
      storageClass: "STANDARD_IA",
      serverSideEncryption: "aws:kms",
      sseKmsKeyId: "kms-key-1",
      tagging: "env=test",
      expectedBucketOwner: "111122223333",
      requestPayer: "requester",
    });
    // Mutating caller's metadata object after construction must not affect upload headers.
    metadata.pipeline = "mutated";

    assert.equal(sink.result, null);
    const stats = await writeParquet(sink, schema, rows, { compression: "zstd" });
    assert.equal(stats.numRows, 2);
    assert.ok(sink.result !== null);
    assert.equal(typeof sink.result.etag, "string");
    assert.equal(typeof sink.result.versionId, "string");

    // Must use exactly one PutObjectCommand and zero multipart calls.
    assert.equal(mock.calls.length, 1);
    assert.ok(mock.calls[0].command instanceof PutObjectCommand);

    const putInput = mock.calls[0].command.input;
    assert.equal(putInput.ContentType, "application/vnd.apache.parquet");
    assert.equal(putInput.CacheControl, "max-age=3600");
    assert.deepEqual(putInput.Metadata, { pipeline: "nightly" });
    assert.equal(putInput.StorageClass, "STANDARD_IA");
    assert.equal(putInput.ServerSideEncryption, "aws:kms");
    assert.equal(putInput.SSEKMSKeyId, "kms-key-1");
    assert.equal(putInput.Tagging, "env=test");
    assert.equal(putInput.ExpectedBucketOwner, "111122223333");
    assert.equal(putInput.RequestPayer, "requester");

    // Round-trip via s3.createSource.
    const readBack = await readParquetRows(
      s3.createSource({ client: mock.client, uri: "s3://lake/small/events.parquet" }),
      { requestedSchema: schema },
    );
    assert.deepEqual(readBack, rows);

    // close() is idempotent and abort() after completion is a no-op.
    const callsAfterRead = mock.calls.length;
    await sink.close();
    await sink.abort("late");
    assert.equal(mock.calls.length, callsAfterRead);
    await assert.rejects(
      () => sink.write(new Uint8Array([1])),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("streams large Parquet files over multipart upload with uniform non-final parts and bounded concurrency", async () => {
    const schema = p.schema({
      id: p.int64(),
      payload: p.string(),
    });
    const rows = Array.from({ length: 1500 }, (_, i) => ({
      id: BigInt(i),
      payload: `row-${i}-${"x".repeat(40)}`,
    }));

    let inFlightParts = 0;
    let peakConcurrency = 0;
    const uploadedPartSizes = [];
    const partSize = 4096;
    const maxConcurrency = 3;

    const mock = createMockS3({
      async beforeSend(cmd) {
        if (cmd instanceof UploadPartCommand) {
          inFlightParts += 1;
          peakConcurrency = Math.max(peakConcurrency, inFlightParts);
          uploadedPartSizes.push({
            partNumber: cmd.input.PartNumber,
            size: cmd.input.Body.byteLength,
          });
          // Deliberately finish earlier parts slower to verify PartNumber sorting on complete.
          await new Promise((r) => setTimeout(r, cmd.input.PartNumber % 2 === 0 ? 2 : 8));
          inFlightParts -= 1;
        }
      },
    });

    const sink = s3.createSink({
      client: mock.client,
      bucket: "lake",
      key: "large/stream.parquet",
      partSize,
      maxConcurrency,
      expectedBucketOwner: "999988887777",
      requestPayer: "requester",
    });

    const writeRes = await withParquetWriter(
      sink,
      schema,
      { compression: "uncompressed", maxRowGroupRows: 500, chunkBytes: 1024 },
      async (writer) => {
        await writer.writeRows(rows.slice(0, 750));
        await writer.writeRows(rows.slice(750));
      },
    );

    assert.equal(writeRes.numRows, rows.length);
    assert.ok(sink.result?.etag);
    assert.equal(mock.uploads.size, 0, "Multipart upload must be finalized");
    assert.ok(uploadedPartSizes.length >= 4, `Expected >=4 parts, got ${uploadedPartSizes.length}`);
    assert.ok(
      peakConcurrency <= maxConcurrency,
      `Peak concurrency ${peakConcurrency} exceeded limit ${maxConcurrency}`,
    );

    // Every non-final part must be cut to exact partSize bytes (required by S3 and R2).
    const sortedParts = [...uploadedPartSizes].sort((a, b) => a.partNumber - b.partNumber);
    for (let i = 0; i < sortedParts.length - 1; i += 1) {
      assert.equal(
        sortedParts[i].size,
        partSize,
        `Non-final part ${sortedParts[i].partNumber} must have exact size ${partSize}`,
      );
    }

    assert.ok(
      sortedParts[sortedParts.length - 1].size > 0 &&
        sortedParts[sortedParts.length - 1].size <= partSize,
    );

    // Verify ExpectedBucketOwner / RequestPayer forwarded to all multipart commands.
    for (const c of mock.calls) {
      assert.equal(c.command.input.ExpectedBucketOwner, "999988887777");
      assert.equal(c.command.input.RequestPayer, "requester");
    }

    // Round-trip verify exact data integrity.
    const roundTripped = await readParquetRows(
      s3.createSource({ client: mock.client, bucket: "lake", key: "large/stream.parquet" }),
      { requestedSchema: schema },
    );
    assert.deepEqual(roundTripped, rows);
  });

  it("protects against caller buffer mutation and exact-partSize single PutObject boundary", async () => {
    const mock = createMockS3();
    const sink = s3.createSink({
      client: mock.client,
      bucket: "b",
      key: "exact.bin",
      partSize: 16,
    });

    const reusable = new Uint8Array(8);
    reusable.fill(0x41);
    await sink.write(reusable);
    reusable.fill(0xff); // Mutate immediately after write returns.

    const second = new Uint8Array(8).fill(0x42);
    await sink.write(second);
    second.fill(0x00);

    await sink.close();

    assert.equal(mock.calls.length, 1);
    assert.ok(mock.calls[0].command instanceof PutObjectCommand);
    const stored = mock.getStored("b", "exact.bin");
    assert.deepEqual(
      Array.from(stored.data),
      [0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42],
    );
  });

  it("aborts incomplete multipart uploads on part failure, writer errors, and mid-create abort", async () => {
    // 1. Part 2 fails -> sibling part cancelled, writer triggers AbortMultipartUpload without aborted signal.
    let siblingAborted = false;
    let abortCmdOptions = null;
    const mockPartFail = createMockS3({
      async beforeSend(cmd, opts) {
        if (cmd instanceof UploadPartCommand) {
          if (cmd.input.PartNumber === 1) {
            return await new Promise((_, reject) => {
              opts?.abortSignal?.addEventListener("abort", () => {
                siblingAborted = true;
                const err = new Error("aborted sibling");
                err.name = "AbortError";
                reject(err);
              });
            });
          }
          if (cmd.input.PartNumber === 2) {
            throw makeS3Error("InternalError", "Simulated S3 500 on part 2", 500);
          }
        }

        if (cmd instanceof AbortMultipartUploadCommand) {
          abortCmdOptions = opts;
        }
      },
    });

    const schema = p.schema({ id: p.int32(), text: p.string() });
    const rows = Array.from({ length: 400 }, (_, i) => ({ id: i, text: `val-${i}-${"z".repeat(40)}` }));
    const failingSink = s3.createSink({
      client: mockPartFail.client,
      bucket: "b",
      key: "fail.parquet",
      partSize: 1024,
      maxConcurrency: 2,
    });

    await assert.rejects(
      () => writeParquet(failingSink, schema, rows, { compression: "uncompressed", chunkBytes: 512 }),
      (err) => err instanceof ParquetError && err.code === "io",
    );
    assert.equal(siblingAborted, true, "In-flight sibling part should be aborted immediately");
    assert.equal(mockPartFail.uploads.size, 0, "Incomplete multipart upload must be aborted");
    assert.ok(mockPartFail.calls.some((c) => c.command instanceof AbortMultipartUploadCommand));
    assert.equal(
      abortCmdOptions?.abortSignal,
      undefined,
      "Cleanup AbortMultipartUpload must not carry an already-aborted signal",
    );
    assert.equal(failingSink.result, null);

    // 2. Abort racing with an in-flight CreateMultipartUpload must still clean up the created UploadId.
    let releaseCreate;
    const createStarted = new Promise((r) => {
      releaseCreate = r;
    });
    let resolveCreateResponse;
    const mockCreateRace = createMockS3({
      async beforeSend(cmd) {
        if (cmd instanceof CreateMultipartUploadCommand) {
          releaseCreate();
          // Simulate S3 completing CreateMultipartUpload on the wire despite local abort race.
          await new Promise((r) => {
            resolveCreateResponse = r;
          });
          mockCreateRace.uploads.set("upload-race", {
            bucket: cmd.input.Bucket,
            key: cmd.input.Key,
            meta: {},
            parts: new Map(),
          });
          return { $metadata: { httpStatusCode: 200 }, UploadId: "upload-race" };
        }
      },
    });

    const raceSink = s3.createSink({
      client: mockCreateRace.client,
      bucket: "b",
      key: "race.parquet",
      partSize: 8,
    });

    const writePromise = raceSink.write(new Uint8Array(20)).catch((e) => e);
    await createStarted;
    const abortPromise = raceSink.abort("cancel during create");
    resolveCreateResponse();
    const writeErr = await writePromise;
    await abortPromise;

    assert.ok(writeErr instanceof ParquetError && writeErr.code === "aborted");
    assert.equal(
      mockCreateRace.uploads.size,
      0,
      "UploadId created during abort race must still be cleaned up via AbortMultipartUpload",
    );

    // 3. Failed AbortMultipartUpload remains retryable.
    let failFirstAbort = true;
    const mockRetryAbort = createMockS3({
      beforeSend(cmd) {
        if (cmd instanceof AbortMultipartUploadCommand && failFirstAbort) {
          failFirstAbort = false;
          throw makeS3Error("ServiceUnavailable", "Transient 503 during abort", 503);
        }
      },
    });

    const retrySink = s3.createSink({
      client: mockRetryAbort.client,
      bucket: "b",
      key: "retry-abort.parquet",
      partSize: 8,
    });

    await retrySink.write(new Uint8Array(12));
    assert.equal(mockRetryAbort.uploads.size, 1);
    await assert.rejects(
      () => retrySink.abort("first attempt"),
      (err) => err instanceof ParquetError && err.code === "io",
    );
    assert.equal(mockRetryAbort.uploads.size, 1);

    await retrySink.abort("second attempt");
    assert.equal(mockRetryAbort.uploads.size, 0);
  });

  it("enforces the S3 10,000-part limit and rejects aborted external signals", async () => {
    const mock = createMockS3();
    const tinySink = s3.createSink({
      client: mock.client,
      bucket: "b",
      key: "too-many-parts.bin",
      partSize: 1,
      maxConcurrency: 16,
    });

    await assert.rejects(
      () => tinySink.write(new Uint8Array(10_001)),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    await tinySink.abort();
    assert.equal(mock.uploads.size, 0);

    const ac = new AbortController();
    ac.abort(new Error("user cancelled"));
    const cancelledSink = s3.createSink({
      client: mock.client,
      bucket: "b",
      key: "cancelled.parquet",
      signal: ac.signal,
    });

    await assert.rejects(
      () => cancelledSink.write(new Uint8Array([1, 2, 3])),
      (err) => err instanceof ParquetError && err.code === "aborted",
    );

    // Concurrent overlapping write() calls on the sink serialize cleanly without duplicate CreateMultipartUpload.
    const overlapMock = createMockS3({
      async beforeSend(cmd) {
        if (cmd instanceof CreateMultipartUploadCommand) {
          await new Promise((r) => setTimeout(r, 10));
        }
      },
    });

    const overlapSink = s3.createSink({
      client: overlapMock.client,
      bucket: "b",
      key: "overlap.bin",
      partSize: 8,
    });

    await Promise.all([
      overlapSink.write(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9])),
      overlapSink.write(new Uint8Array([10, 11, 12])),
      overlapSink.close(),
    ]);

    assert.equal(
      overlapMock.calls.filter((c) => c.command instanceof CreateMultipartUploadCommand).length,
      1,
    );
    assert.deepEqual(
      Array.from(overlapMock.getStored("b", "overlap.bin").data),
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    );

    // Concurrent initial readAt calls under pinETag detect mismatched ETags even without server 412.
    let readSeq = 0;
    const tearMock = createMockS3({
      async beforeSend(cmd) {
        if (cmd instanceof GetObjectCommand) {
          const seq = ++readSeq;
          return {
            $metadata: { httpStatusCode: 206 },
            ContentRange: `bytes 0-3/8`,
            ETag: seq === 1 ? '"etag-a"' : '"etag-b"',
            Body: makeSdkBody(new Uint8Array([1, 2, 3, 4])),
          };
        }
      },
    });

    const tearSrc = s3.createSource({
      client: tearMock.client,
      bucket: "b",
      key: "tear.bin",
      pinETag: true,
    });

    const [first, second] = await Promise.allSettled([
      tearSrc.readAt(0, 4),
      tearSrc.readAt(0, 4),
    ]);

    assert.equal(first.status, "fulfilled");
    assert.equal(second.status, "rejected");
    assert.ok(second.reason instanceof ParquetError && second.reason.code === "io");
  });
});
