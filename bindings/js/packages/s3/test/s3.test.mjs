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

  it("validates s3.createSource options upfront without I/O", () => {
    const { client, calls } = createMockS3();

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

});
