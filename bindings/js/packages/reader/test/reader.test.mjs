import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import process from "node:process";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { GetObjectCommand } from "@aws-sdk/client-s3";
import { isParquetError } from "@par1/core";
import * as readerMod from "@par1/reader";
import {
  ParquetError,
  col,
  compiledFeatures,
  createAsyncBufferSource,
  isReaderAvailable,
  openParquet,
  openParquetSync,
  p,
  readMetadata,
  readMetadataSync,
  readParquet,
  readParquetRows,
  schema,
  version,
} from "@par1/reader";
import { s3 } from "@par1/s3";
import { createNativeLoader, resolvePlatformTriple } from "../dist/engine/native/loader.js";
import { resolvePlatformTriple as resolveScriptPlatformTriple } from "../../../scripts/platform.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const samplePath = resolve(__dirname, "..", "..", "par1", "test", "fixtures", "sample.parquet");

describe("@par1/reader standalone package", () => {
  it("loads reader-only native binary and reports reader=true, writer=false", () => {
    assert.equal(version(), "0.2.0");
    assert.equal(isReaderAvailable(), true);
    const features = compiledFeatures();
    assert.strictEqual(compiledFeatures(), features);
    assert.equal(features.reader, true);
    assert.equal(features.writer, false);
    assert.ok(features.codecs.includes("snappy"));
    assert.ok(features.codecs.includes("zstd"));
    assert.ok(features.codecs.includes("lz4"));
    assert.ok(features.codecs.includes("gzip"));
    assert.ok(features.codecs.includes("brotli"));
  });

  it("prefers PAR1_READER_NATIVE_LIBRARY_PATH over NAPI_RS_NATIVE_LIBRARY_PATH", () => {
    const triple = resolvePlatformTriple();
    const readerBin = resolve(__dirname, "..", `par1-reader.${triple}.node`);
    const prevReader = process.env.PAR1_READER_NATIVE_LIBRARY_PATH;
    const prevNapi = process.env.NAPI_RS_NATIVE_LIBRARY_PATH;

    try {
      process.env.PAR1_READER_NATIVE_LIBRARY_PATH = readerBin;
      process.env.NAPI_RS_NATIVE_LIBRARY_PATH = resolve(__dirname, "nonexistent-override.node");
      const customLoader = createNativeLoader({
        packageName: "@par1/reader",
        binaryPrefix: "par1-reader",
        envVars: ["PAR1_READER_NATIVE_LIBRARY_PATH", "NAPI_RS_NATIVE_LIBRARY_PATH"],
        fromUrl: import.meta.url,
      });

      const f = customLoader.compiledFeatures();
      assert.equal(f.reader, true);
      assert.equal(f.writer, false);
    } finally {
      if (prevReader === undefined) delete process.env.PAR1_READER_NATIVE_LIBRARY_PATH;
      else process.env.PAR1_READER_NATIVE_LIBRARY_PATH = prevReader;
      if (prevNapi === undefined) delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
      else process.env.NAPI_RS_NATIVE_LIBRARY_PATH = prevNapi;
    }
  });

  it("exposes strictly scoped reader API and Zod-style p namespace", () => {
    assert.strictEqual(p.schema, schema);
    assert.strictEqual(p.openParquet, openParquet);
    assert.strictEqual(p.readParquetRows, readParquetRows);
    assert.equal("p" in p, false);
    assert.equal("t" in p, false);
    assert.equal("t" in readerMod, false);
    assert.equal("writeParquet" in p, false);
    assert.equal("createParquetWriter" in p, false);
    assert.equal("isWriterAvailable" in readerMod, false);
    assert.strictEqual(readerMod.int64, p.int64);
    assert.strictEqual(readerMod.string, p.string);
    assert.strictEqual(readerMod.null, p.null);
  });

  it("reads local, buffer, sync, filtered, and sliced batches without writer support", async () => {
    const sampleBytes = new Uint8Array(readFileSync(samplePath));
    const metaPath = await readMetadata(samplePath);
    const metaBuf = readMetadataSync(sampleBytes);
    assert.equal(metaPath.numRows, 40);
    assert.equal(metaBuf.numRows, 40);

    const allRows = await readParquetRows(samplePath);
    assert.equal(allRows.length, 40);

    // Web Blob is accepted directly as ParquetInput without manual adapter wrapping.
    const blobRows = await readParquetRows(new Blob([sampleBytes]));
    assert.equal(blobRows.length, 40);

    const firstFieldName = metaBuf.schema.fields[0].name;
    const batches = await readParquet(sampleBytes, {
      columns: [firstFieldName],
      batchSize: 16,
    });
    const totalRows = batches.reduce((acc, b) => acc + b.numRows, 0);
    assert.equal(totalRows, 40);

    const sliced = batches[0].slice(2, 5);
    assert.equal(sliced.numRows, 5);
    assert.equal(sliced.toRows().length, 5);

    // Sync reader handle and filter expression work standalone.
    const syncFile = openParquetSync(sampleBytes);
    try {
      let syncCount = 0;
      for (const batch of syncFile.scan({ batchSize: 20 })) {
        syncCount += batch.numRows;
      }

      assert.equal(syncCount, 40);
    } finally {
      syncFile.close();
    }

    const asyncFile = await openParquet(samplePath);
    try {
      const filtered = [];
      for await (const batch of asyncFile.scan({
        filter: col(firstFieldName).isNotNull(),
      })) {
        filtered.push(...batch.toRows());
      }

      assert.ok(filtered.length > 0 && filtered.length <= 40);
    } finally {
      await asyncFile.close();
    }
  });

  it("reads directly from @par1/s3 AsyncReadSource and preserves ParquetError codes", async () => {
    const sampleBytes = new Uint8Array(readFileSync(samplePath));
    const mockClient = {
      async send(cmd) {
        if (cmd instanceof GetObjectCommand) {
          const range = cmd.input.Range ?? "";
          const suffix = /^bytes=-(\d+)$/.exec(range);
          if (suffix) {
            const start = Math.max(0, sampleBytes.byteLength - Number(suffix[1]));
            const slice = sampleBytes.subarray(start);
            return {
              $metadata: { httpStatusCode: 206 },
              ContentRange: `bytes ${start}-${sampleBytes.byteLength - 1}/${sampleBytes.byteLength}`,
              ETag: '"reader-etag"',
              Body: { async transformToByteArray() { return slice.slice(); } },
            };
          }

          const bounded = /^bytes=(\d+)-(\d+)$/.exec(range);
          if (bounded) {
            const s = Number(bounded[1]);
            const e = Number(bounded[2]);
            const slice = sampleBytes.subarray(s, e + 1);
            return {
              $metadata: { httpStatusCode: 206 },
              ContentRange: `bytes ${s}-${e}/${sampleBytes.byteLength}`,
              ETag: '"reader-etag"',
              Body: { async transformToByteArray() { return slice.slice(); } },
            };
          }
        }

        throw new Error("Unexpected command");
      },
    };

    const source = s3.createSource({
      client: mockClient,
      uri: "s3://reader-test-bucket/sample.parquet",
    });
    const rows = await readParquetRows(source);
    assert.equal(rows.length, 40);

    const ac = new AbortController();
    ac.abort(new Error("cancelled"));
    await assert.rejects(
      () => openParquet(source, { signal: ac.signal }),
      (err) => err instanceof ParquetError && isParquetError(err) && err.code === "aborted",
    );

    // Identical AbortError from S3 client must report code "aborted" and preserve cause
    // across all three phases: initial suffix read, metadata Range GET, and scan Range GET.
    const makeAbortingS3Client = (phase) => {
      const abortErr = new DOMException("sdk request aborted", "AbortError");
      let suffixBytesRequested = 0;
      let rangeCalls = 0;

      return {
        abortErr,
        get suffixBytesRequested() {
          return suffixBytesRequested;
        },

        get rangeCalls() {
          return rangeCalls;
        },

        client: {
          async send(cmd) {
            if (cmd instanceof GetObjectCommand) {
              const range = cmd.input.Range ?? "";
              const suffix = /^bytes=-(\d+)$/.exec(range);
              if (suffix) {
                suffixBytesRequested = Number(suffix[1]);
                if (phase === "suffix") {
                  throw abortErr;
                }
                const start = Math.max(0, sampleBytes.byteLength - suffixBytesRequested);
                const slice = sampleBytes.subarray(start);
                return {
                  $metadata: { httpStatusCode: 206 },
                  ContentRange: `bytes ${start}-${sampleBytes.byteLength - 1}/${sampleBytes.byteLength}`,
                  ETag: '"reader-etag"',
                  Body: { async transformToByteArray() { return slice.slice(); } },
                };
              }

              rangeCalls += 1;
              throw abortErr;
            }

            throw new Error("Unexpected command");
          },
        },
      };
    };

    const suffixAbort = makeAbortingS3Client("suffix");
    await assert.rejects(
      () =>
        openParquet(
          s3.createSource({ client: suffixAbort.client, uri: "s3://b/sample.parquet" }),
        ),
      (err) =>
        isParquetError(err) && err.code === "aborted" && err.cause === suffixAbort.abortErr,
    );

    // Metadata Range GET failure: footerSizeHint=64 is smaller than sample.parquet's footer,
    // so openParquet itself must issue a bounded Range GET and fail before scan begins.
    const metaRangeAbort = makeAbortingS3Client("meta-range");
    await assert.rejects(
      () =>
        openParquet(
          s3.createSource({ client: metaRangeAbort.client, uri: "s3://b/sample.parquet" }),
          { footerSizeHint: 64 },
        ),
      (err) =>
        isParquetError(err) && err.code === "aborted" && err.cause === metaRangeAbort.abortErr,
    );
    assert.equal(metaRangeAbort.suffixBytesRequested, 64);
    assert.ok(metaRangeAbort.rangeCalls >= 1);

    // Scan Range GET failure: full footer arrives in the suffix read so openParquet succeeds,
    // then scan.nextBatch() issues a data-page Range GET that fails with AbortError.
    const scanRangeAbort = makeAbortingS3Client("scan-range");
    const openedForScanAbort = await openParquet(
      s3.createSource({ client: scanRangeAbort.client, uri: "s3://b/sample.parquet" }),
    );
    try {
      assert.equal(scanRangeAbort.rangeCalls, 0);
      await assert.rejects(
        () => openedForScanAbort.scan().nextBatch(),
        (err) =>
          isParquetError(err) && err.code === "aborted" && err.cause === scanRangeAbort.abortErr,
      );
      assert.ok(scanRangeAbort.rangeCalls >= 1);
    } finally {
      await openedForScanAbort.close();
    }

    // S3 403 error on both Metadata Range GET and Scan Range GET preserves code "io" and AWS cause.
    const awsDenied = Object.assign(new Error("Access Denied"), {
      name: "AccessDenied",
      $metadata: { httpStatusCode: 403 },
    });

    const makeDeniedRangeSource = () =>
      s3.createSource({
        uri: "s3://b/sample.parquet",
        client: {
          async send(cmd) {
            if (cmd instanceof GetObjectCommand) {
              const range = cmd.input.Range ?? "";
              const suffix = /^bytes=-(\d+)$/.exec(range);
              if (suffix) {
                const reqLen = Number(suffix[1]);
                const start = Math.max(0, sampleBytes.byteLength - reqLen);
                const slice = sampleBytes.subarray(start);
                return {
                  $metadata: { httpStatusCode: 206 },
                  ContentRange: `bytes ${start}-${sampleBytes.byteLength - 1}/${sampleBytes.byteLength}`,
                  ETag: '"reader-etag"',
                  Body: { async transformToByteArray() { return slice.slice(); } },
                };
              }

              throw awsDenied;
            }

            throw new Error("Unexpected command");
          },
        },
      });

    await assert.rejects(
      () => openParquet(makeDeniedRangeSource(), { ioHints: { footerPrefetchBytes: 64 } }),
      (err) => isParquetError(err) && err.code === "io" && err.cause === awsDenied,
    );

    const openedForScan403 = await openParquet(makeDeniedRangeSource());
    try {
      await assert.rejects(
        () => openedForScan403.scan().nextBatch(),
        (err) => isParquetError(err) && err.code === "io" && err.cause === awsDenied,
      );
    } finally {
      await openedForScan403.close();
    }

    // Custom AsyncReadSource errors on Scan Range GET preserve both plain Error -> "io"+cause
    // and cross-copy ParquetError codes/causes without losing metadata across native calls.
    const plainNetErr = new Error("socket hang up");
    const plainErrSource = {
      byteLength: sampleBytes.byteLength,
      async readSuffix(length) {
        const start = Math.max(0, sampleBytes.byteLength - length);
        return { fileSize: sampleBytes.byteLength, data: sampleBytes.subarray(start) };
      },

      async readAt() {
        throw plainNetErr;
      },
    };

    await assert.rejects(
      () => readParquetRows(plainErrSource),
      (err) => isParquetError(err) && err.code === "io" && err.cause === plainNetErr,
    );

    const rootCause = new Error("custom failure");
    const foreignGeneral = new Error("foreign general");
    foreignGeneral.name = "ParquetError";
    foreignGeneral.code = "general";
    foreignGeneral.cause = rootCause;
    Object.defineProperty(foreignGeneral, Symbol.for("par1.parquetError"), { value: true });

    const foreignBufSrc = createAsyncBufferSource({
      byteLength: 16,
      slice() {
        throw foreignGeneral;
      },
    });

    await assert.rejects(
      () => foreignBufSrc.readAt(0, 4),
      (err) =>
        isParquetError(err) &&
        err.code === "general" &&
        err.message === "foreign general" &&
        err.cause === rootCause,
    );

    const foreignInvalid = new Error("bad object key");
    foreignInvalid.name = "ParquetError";
    foreignInvalid.code = "invalid-input";
    foreignInvalid.cause = rootCause;
    Object.defineProperty(foreignInvalid, Symbol.for("par1.parquetError"), { value: true });

    const foreignRangeSource = {
      byteLength: sampleBytes.byteLength,
      async readSuffix(length) {
        const start = Math.max(0, sampleBytes.byteLength - length);
        return { fileSize: sampleBytes.byteLength, data: sampleBytes.subarray(start) };
      },

      async readAt() {
        throw foreignInvalid;
      },
    };

    await assert.rejects(
      () => readParquetRows(foreignRangeSource),
      (err) =>
        isParquetError(err) &&
        err.code === "invalid-input" &&
        err.message === "bad object key" &&
        err.cause === rootCause,
    );
  });

  it("emits zero writer modules in dist/ and maintains an acyclic import graph", () => {
    assert.equal(resolvePlatformTriple(), resolveScriptPlatformTriple());

    const pkgRoot = resolve(__dirname, "..");
    const pkgJson = JSON.parse(readFileSync(join(pkgRoot, "package.json"), "utf8"));
    const distDir = join(pkgRoot, "dist");
    const allFiles = [];
    const jsFiles = [];

    const walk = (dir) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(full);
        } else {
          const rel = relative(distDir, full).replaceAll("\\", "/");
          allFiles.push(rel);
          if (entry.name.endsWith(".js")) {
            jsFiles.push(full);
          }
        }
      }
    };

    walk(distDir);
    assert.ok(jsFiles.length > 0);

    for (const rel of allFiles) {
      assert.equal(
        rel.includes("engine/writer/") || rel.includes("writer-types"),
        false,
        `@par1/reader dist/ must not emit writer artifact ${rel}`,
      );
    }

    const resolveSubpathImport = (spec) => {
      const target = pkgJson.imports?.[spec];
      const rel = typeof target === "string" ? target : target?.default;
      assert.ok(typeof rel === "string", `Unmapped package import ${spec}`);
      return resolve(pkgRoot, rel);
    };

    const stripComments = (src) => src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    const specRe = /(?:import|export)\s+(?:[^"'`]*?\s+from\s+)?["']([.#][^"']+)["']/g;
    const graph = new Map();

    for (const file of jsFiles) {
      const src = stripComments(readFileSync(file, "utf8"));
      const deps = [];
      for (const match of src.matchAll(specRe)) {
        const spec = match[1];
        deps.push(spec.startsWith("#") ? resolveSubpathImport(spec) : resolve(dirname(file), spec));
      }
      graph.set(file, deps);
    }

    const state = new Map();
    const dfs = (node, stack) => {
      state.set(node, 1);
      for (const dep of graph.get(node) ?? []) {
        const st = state.get(dep) ?? 0;
        if (st === 1) {
          const cycle = [...stack.slice(stack.indexOf(dep)), dep].map((f) =>
            relative(distDir, f),
          );
          assert.fail(`Circular runtime import detected in @par1/reader dist/: ${cycle.join(" -> ")}`);
        }
        if (st === 0) dfs(dep, [...stack, dep]);
      }
      state.set(node, 2);
    };

    for (const file of jsFiles) {
      if ((state.get(file) ?? 0) === 0) dfs(file, [file]);
    }
  });
});
