import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  col,
  createAsyncBufferSource,
  createHttpSource,
  openParquet,
  readMetadata,
  readParquetRows,
} from "@par1/par1/reader";
import { SAMPLE_BYTES } from "../fixtures/paths.mjs";

function makeRangeFetch(mode = "standard") {
  const log = [];
  const fn = async (_input, init) => {
    const total = SAMPLE_BYTES.byteLength;
    const method = init?.method ?? "GET";
    const headers = new Headers(init?.headers);
    const range = headers.get("range");
    log.push({ method, range });

    if (mode === "404") {
      return new Response("not found", { status: 404, statusText: "Not Found" });
    }
    if (mode === "head-no-cl") {
      if (method === "HEAD") return new Response(null, { status: 200 });
      return new Response(null, { status: 501 });
    }
    if (mode === "short-206") {
      return new Response(SAMPLE_BYTES.subarray(0, 4), {
        status: 206,
        headers: { "Content-Range": `bytes 0-3/${total}` },
      });
    }

    if (method === "HEAD") {
      return new Response(null, {
        status: 200,
        headers: { "Content-Length": String(total), "Accept-Ranges": "bytes" },
      });
    }

    if (mode === "200-only") {
      return new Response(SAMPLE_BYTES, {
        status: 200,
        headers: { "Content-Length": String(total) },
      });
    }

    if (range && /^bytes=-(\d+)$/.test(range)) {
      if (mode === "501-head") {
        return new Response(null, { status: 501 });
      }
      if (mode === "416-content-range") {
        return new Response(null, {
          status: 416,
          headers: { "Content-Range": `bytes */${total}` },
        });
      }

      const suffixLen = Math.min(total, Number(/^bytes=-(\d+)$/.exec(range)[1]));
      const start = total - suffixLen;
      const body = SAMPLE_BYTES.subarray(start, total);
      return new Response(body, {
        status: 206,
        headers: {
          "Content-Range": `bytes ${start}-${total - 1}/${total}`,
          "Content-Length": String(body.byteLength),
        },
      });
    }

    if (range && /^bytes=(\d+)-(\d+)$/.test(range)) {
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(range);
      const start = Number(s);
      const end = Math.min(total - 1, Number(e));
      const body = SAMPLE_BYTES.subarray(start, end + 1);
      return new Response(body, {
        status: 206,
        headers: {
          "Content-Range": `bytes ${start}-${end}/${total}`,
          "Content-Length": String(body.byteLength),
        },
      });
    }

    return new Response(null, { status: 416 });
  };

  return { fn, log };
}

describe("@par1/par1 reader HTTP & AsyncBuffer sources", () => {
  it("reads from AsyncBuffer and Web Blob inputs directly and via createAsyncBufferSource", async () => {
    let sliceCalls = 0;
    const asyncBuf = {
      byteLength: SAMPLE_BYTES.byteLength,
      async slice(start, end) {
        sliceCalls += 1;
        return SAMPLE_BYTES.subarray(start, end ?? SAMPLE_BYTES.byteLength);
      },
    };

    const bufRows = await readParquetRows(createAsyncBufferSource(asyncBuf), {
      columns: ["id", "city"],
      filter: col("id").eq(38),
      int64: "number",
    });
    assert.equal(bufRows.length, 1);
    assert.equal(bufRows[0].id, 38);
    assert.ok(sliceCalls >= 1);

    const blob = new Blob([SAMPLE_BYTES]);
    const directBlobRows = await readParquetRows(blob, {
      columns: ["id"],
      filter: col("id").eq(12),
      int64: "number",
    });
    assert.deepEqual(directBlobRows, [{ id: 12 }]);

    const directBlobMeta = await readMetadata(blob);
    assert.equal(directBlobMeta.numRows, 40);

    const blobRows = await readParquetRows(createAsyncBufferSource(blob), {
      columns: ["id"],
      filter: col("id").eq(12),
      int64: "number",
    });
    assert.deepEqual(blobRows, [{ id: 12 }]);
  });

  it("handles HTTP Range, HEAD fallback, 416 Content-Range, 200 full-body, and error status codes", async () => {
    // Standard single-RTT suffix + concurrent scan.nextBatch() safety
    const std = makeRangeFetch("standard");
    const httpFile = await openParquet(
      createHttpSource("https://example.invalid/sample.parquet", { fetch: std.fn }),
    );
    try {
      assert.equal(httpFile.numRows, 40);
      assert.equal(std.log.length, 1);

      const scan = httpFile.scan({ columns: ["id"], batchSize: 15 });
      const [b1, b2] = await Promise.all([scan.nextBatch(), scan.nextBatch()]);
      assert.ok(b1 !== null && b1.numRows > 0);
      assert.ok(b2 !== null && b2.numRows > 0);
      await scan.close();
    } finally {
      await httpFile[Symbol.asyncDispose]();
    }

    // Known byteLength skips bytes=-N and HEAD completely
    const known = makeRangeFetch("standard");
    const knownMeta = await readMetadata(
      createHttpSource("https://example.invalid/sample.parquet", {
        fetch: known.fn,
        byteLength: SAMPLE_BYTES.byteLength,
      }),
    );
    assert.equal(knownMeta.numRows, 40);
    assert.equal(known.log.length, 1);
    assert.equal(known.log[0].method, "GET");
    assert.match(known.log[0].range, /^bytes=0-/);

    // 501 triggers HEAD fallback
    const headFb = makeRangeFetch("501-head");
    const headMeta = await readMetadata(
      createHttpSource("https://example.invalid/sample.parquet", { fetch: headFb.fn }),
    );
    assert.equal(headMeta.numRows, 40);
    assert.ok(headFb.log.some((e) => e.method === "HEAD"));

    // 416 with Content-Range: bytes */<total> avoids HEAD
    const r416 = makeRangeFetch("416-content-range");
    const m416 = await readMetadata(
      createHttpSource("https://example.invalid/sample.parquet", { fetch: r416.fn }),
    );
    assert.equal(m416.numRows, 40);
    assert.equal(r416.log.some((e) => e.method === "HEAD"), false);

    // 200 OK full-body fallback
    const full200 = makeRangeFetch("200-only");
    const m200 = await readMetadata(
      createHttpSource("https://example.invalid/sample.parquet", { fetch: full200.fn }),
    );
    assert.equal(m200.numRows, 40);

    // 404 fails immediately without HEAD
    const r404 = makeRangeFetch("404");
    await assert.rejects(
      () => readMetadata(createHttpSource("https://example.invalid/missing.parquet", { fetch: r404.fn })),
      (err) => err instanceof ParquetError && err.code === "io",
    );
    assert.equal(r404.log.length, 1);

    // HEAD without Content-Length rejects (does NOT coerce null to 0)
    const noCl = makeRangeFetch("head-no-cl");
    await assert.rejects(
      () => readMetadata(createHttpSource("https://example.invalid/nocl.parquet", { fetch: noCl.fn })),
      (err) => err instanceof ParquetError && err.code === "io",
    );

    // Short 206 preserves ParquetError("eof") through NativeMetadataDriver
    const short206 = makeRangeFetch("short-206");
    await assert.rejects(
      () =>
        readMetadata(
          createHttpSource("https://example.invalid/short.parquet", {
            fetch: short206.fn,
            byteLength: SAMPLE_BYTES.byteLength,
          }),
        ),
      (err) => err instanceof ParquetError && err.code === "eof",
    );

    // Network transport failure surfaces as ParquetError("io")
    await assert.rejects(
      () =>
        openParquet(
          createHttpSource("https://example.invalid/unreachable.parquet", {
            fetch: async () => {
              throw new TypeError("fetch failed");
            },
          }),
        ),
      (err) => err instanceof ParquetError && err.code === "io",
    );
  });

  it("pins strong ETags by default, handles caller If-Match headers, and cancels weak ETag mismatch streams", async () => {
    let currentEtag = '"etag-v1"';
    const seenIfMatches = [];

    const etagUrlSource = createHttpSource("https://example.test/mutating.parquet", {
      async fetch(_url, init) {
        const hdrs = new Headers(init?.headers);
        const ifMatch = hdrs.get("if-match");
        seenIfMatches.push(ifMatch);
        if (ifMatch !== null && ifMatch !== currentEtag) {
          return new Response(null, { status: 412, statusText: "Precondition Failed" });
        }

        const range = hdrs.get("range") ?? "";
        const suffix = /^bytes=-(\d+)$/.exec(range);
        if (suffix) {
          const reqLen = Number(suffix[1]);
          const start = Math.max(0, SAMPLE_BYTES.byteLength - reqLen);
          const slice = SAMPLE_BYTES.subarray(start);
          return new Response(slice, {
            status: 206,
            headers: {
              "content-range": `bytes ${start}-${SAMPLE_BYTES.byteLength - 1}/${SAMPLE_BYTES.byteLength}`,
              etag: currentEtag,
            },
          });
        }

        const bounded = /^bytes=(\d+)-(\d+)$/.exec(range);
        const lo = Number(bounded[1]);
        const hi = Number(bounded[2]);
        return new Response(SAMPLE_BYTES.subarray(lo, hi + 1), {
          status: 206,
          headers: {
            "content-range": `bytes ${lo}-${hi}/${SAMPLE_BYTES.byteLength}`,
            etag: currentEtag,
          },
        });
      },
    });

    const urlFile = await openParquet(etagUrlSource);
    try {
      currentEtag = '"etag-v2"';
      await assert.rejects(
        () => urlFile.scan().nextBatch(),
        (err) =>
          err instanceof ParquetError &&
          err.code === "io" &&
          /412/.test(err.message) &&
          /pinETag: false/.test(err.message),
      );
      assert.equal(seenIfMatches[0], null);
      assert.equal(seenIfMatches[1], '"etag-v1"');
    } finally {
      await urlFile.close();
    }

    // Caller-provided If-Match expressions (* or ETag lists) are evaluated by the
    // server and must not trigger false client-side ETag mismatch errors.
    for (const ifMatchExpr of ["*", '"v1", "v2"']) {
      const seen = [];
      const customIfMatchSrc = createHttpSource("https://example.test/ifmatch.parquet", {
        byteLength: SAMPLE_BYTES.byteLength,
        headers: { "If-Match": ifMatchExpr },
        async fetch(_url, init) {
          seen.push(new Headers(init?.headers).get("if-match"));
          return new Response(SAMPLE_BYTES.subarray(0, 4), {
            status: 206,
            headers: { etag: '"v1"' },
          });
        },
      });

      const got = await customIfMatchSrc.readAt(0, 4);
      assert.equal(got.byteLength, 4);
      assert.deepEqual(seen, [ifMatchExpr]);
    }

    // Specifying both options.ifMatch and headers["If-Match"] must fail fast.
    assert.throws(
      () =>
        createHttpSource("https://example.test/conflict.parquet", {
          ifMatch: '"v1"',
          headers: { "If-Match": '"v2"' },
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Weak ETag mismatch detected on response without sending invalid If-Match,
    // and mismatched HTTP response streams must be cancelled immediately.
    let weakSeq = 0;
    let mismatchBodyCancelled = false;
    const weakUrlSrc = createHttpSource("https://example.test/weak.parquet", {
      byteLength: SAMPLE_BYTES.byteLength,
      async fetch(_url, init) {
        const hdrs = new Headers(init?.headers);
        assert.equal(hdrs.get("if-match"), null, "Weak ETag must not be sent in If-Match");
        weakSeq += 1;
        const seq = weakSeq;

        const body = new ReadableStream({
          start(controller) {
            controller.enqueue(SAMPLE_BYTES.subarray(0, 4));
            if (seq === 1) {
              controller.close();
            }
          },

          cancel() {
            if (seq === 2) {
              mismatchBodyCancelled = true;
            }
          },
        });

        return new Response(body, {
          status: 206,
          headers: { etag: weakSeq === 1 ? 'W/"v1"' : 'W/"v2"' },
        });
      },
    });

    await weakUrlSrc.readAt(0, 4);
    await assert.rejects(
      () => weakUrlSrc.readAt(0, 4),
      (err) =>
        err instanceof ParquetError &&
        err.code === "io" &&
        /ETag changed/.test(err.message) &&
        /pinETag: false/.test(err.message),
    );
    assert.equal(mismatchBodyCancelled, true, "Mismatched HTTP response body must be cancelled");
  });
});
