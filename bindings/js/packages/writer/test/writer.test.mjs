import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import process from "node:process";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { PutObjectCommand } from "@aws-sdk/client-s3";
import { isParquetError } from "@par1/core";
import * as readerMod from "@par1/reader";
import { s3 } from "@par1/s3";
import * as writerMod from "@par1/writer";
import {
  ParquetError,
  compiledFeatures,
  createParquetWriter,
  isWriterAvailable,
  p,
  schema,
  version,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/writer";
import { createNativeLoader, resolvePlatformTriple } from "../dist/engine/native/loader.js";
import { resolvePlatformTriple as resolveScriptPlatformTriple } from "../../../scripts/platform.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DECODER = new TextDecoder();

describe("@par1/writer standalone package", () => {
  it("loads writer-only native binary and reports reader=false, writer=true", () => {
    assert.equal(version(), "0.2.0");
    assert.equal(isWriterAvailable(), true);
    const features = compiledFeatures();
    assert.strictEqual(compiledFeatures(), features);
    assert.equal(features.reader, false);
    assert.equal(features.writer, true);
    assert.ok(features.codecs.includes("snappy"));
    assert.ok(features.codecs.includes("zstd"));
    assert.ok(features.codecs.includes("lz4"));
    assert.ok(features.codecs.includes("gzip"));
    assert.ok(features.codecs.includes("brotli"));
  });

  it("prefers PAR1_WRITER_NATIVE_LIBRARY_PATH over NAPI_RS_NATIVE_LIBRARY_PATH", () => {
    const triple = resolvePlatformTriple();
    const writerBin = resolve(__dirname, "..", `par1-writer.${triple}.node`);
    const prevWriter = process.env.PAR1_WRITER_NATIVE_LIBRARY_PATH;
    const prevNapi = process.env.NAPI_RS_NATIVE_LIBRARY_PATH;

    try {
      process.env.PAR1_WRITER_NATIVE_LIBRARY_PATH = writerBin;
      process.env.NAPI_RS_NATIVE_LIBRARY_PATH = resolve(__dirname, "nonexistent-override.node");
      const customLoader = createNativeLoader({
        packageName: "@par1/writer",
        binaryPrefix: "par1-writer",
        envVars: ["PAR1_WRITER_NATIVE_LIBRARY_PATH", "NAPI_RS_NATIVE_LIBRARY_PATH"],
        fromUrl: import.meta.url,
      });

      const f = customLoader.compiledFeatures();
      assert.equal(f.reader, false);
      assert.equal(f.writer, true);
    } finally {
      if (prevWriter === undefined) delete process.env.PAR1_WRITER_NATIVE_LIBRARY_PATH;
      else process.env.PAR1_WRITER_NATIVE_LIBRARY_PATH = prevWriter;
      if (prevNapi === undefined) delete process.env.NAPI_RS_NATIVE_LIBRARY_PATH;
      else process.env.NAPI_RS_NATIVE_LIBRARY_PATH = prevNapi;
    }
  });

  it("exposes strictly scoped writer API and Zod-style p namespace", () => {
    assert.strictEqual(p.schema, schema);
    assert.strictEqual(p.writeParquet, writeParquet);
    assert.strictEqual(p.writeParquetToBufferSync, writeParquetToBufferSync);
    assert.equal("p" in p, false);
    assert.equal("t" in p, false);
    assert.equal("t" in writerMod, false);
    assert.equal("getStreamSink" in writerMod, false);
    assert.equal("createStreamSink" in writerMod, false);
    assert.equal("openParquet" in p, false);
    assert.equal("readParquet" in p, false);
    assert.equal("isReaderAvailable" in writerMod, false);
    assert.strictEqual(writerMod.int64, p.int64);
    assert.strictEqual(writerMod.string, p.string);
    assert.strictEqual(writerMod.null, p.null);
  });

  it("writes sync buffer, async buffer, streaming files, and S3 sinks standalone", async () => {
    const events = p.schema({
      id: p.int64(),
      city: p.string().nullable(),
      score: p.float32(),
    });

    const syncBytes = writeParquetToBufferSync(
      events,
      {
        id: new BigInt64Array([1n, 2n]),
        city: ["Seoul", null],
        score: new Float32Array([1.5, 2.5]),
      },
      { compression: "zstd" },
    );

    assert.equal(DECODER.decode(syncBytes.subarray(0, 4)), "PAR1");
    assert.equal(DECODER.decode(syncBytes.subarray(syncBytes.byteLength - 4)), "PAR1");

    const asyncBytes = await writeParquetToBuffer(
      events,
      [{ id: 3n, city: "Busan", score: 3.5 }],
      { compression: "lz4" },
    );
    assert.equal(DECODER.decode(asyncBytes.subarray(0, 4)), "PAR1");

    const dir = mkdtempSync(join(tmpdir(), "par1-writer-file-"));
    try {
      const filePath = join(dir, "out.parquet");
      const fileRes = await withParquetWriter(filePath, events, { compression: "snappy" }, async (w) => {
        await w.writeRows([{ id: 4n, city: "Incheon", score: 4.5 }]);
      });
      assert.equal(fileRes.numRows, 1);
      const written = new Uint8Array(readFileSync(filePath));
      assert.equal(DECODER.decode(written.subarray(0, 4)), "PAR1");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    // Stream directly into @par1/s3 AsyncWriteSink and preserve abort errors.
    let uploaded = new Uint8Array(0);
    const mockClient = {
      async send(cmd) {
        if (cmd instanceof PutObjectCommand) {
          uploaded = cmd.input.Body.slice();
          return { $metadata: { httpStatusCode: 200 }, ETag: '"writer-etag"' };
        }
        throw new Error("Unexpected command");
      },
    };

    const sink = s3.createSink({ client: mockClient, uri: "s3://writer-test-bucket/events.parquet" });
    const s3Res = await writeParquet(
      sink,
      events,
      [{ id: 5n, city: "Daegu", score: 5.5 }],
      { compression: "zstd" },
    );

    assert.equal(s3Res.numRows, 1);
    assert.equal(sink.result?.etag, '"writer-etag"');
    assert.equal(DECODER.decode(uploaded.subarray(0, 4)), "PAR1");

    const ac = new AbortController();
    ac.abort(new Error("stop"));
    await assert.rejects(
      () => createParquetWriter({ write() {} }, events, { signal: ac.signal }),
      (err) => err instanceof ParquetError && isParquetError(err) && err.code === "aborted",
    );

    // Cross-copy ParquetError("general") from WritableStream preserves code "general".
    const sinkCause = new Error("downstream policy");
    const foreignGeneral = new Error("foreign sink general");
    foreignGeneral.name = "ParquetError";
    foreignGeneral.code = "general";
    foreignGeneral.cause = sinkCause;
    Object.defineProperty(foreignGeneral, Symbol.for("par1.parquetError"), { value: true });

    const failingStream = new WritableStream({
      write() {
        throw foreignGeneral;
      },
    });

    await assert.rejects(
      () => writeParquet(failingStream, events, [{ id: 1n, city: "Seoul", score: 1.5 }]),
      (err) =>
        isParquetError(err) &&
        err.code === "general" &&
        err.message === "foreign sink general" &&
        err.cause === sinkCause,
    );
  });

  it("interoperates with @par1/reader in the same process with isolated native binaries", async () => {
    assert.deepEqual(readerMod.compiledFeatures().reader, true);
    assert.deepEqual(readerMod.compiledFeatures().writer, false);
    assert.deepEqual(compiledFeatures().reader, false);
    assert.deepEqual(compiledFeatures().writer, true);

    const events = p.schema({
      id: p.int64(),
      city: p.string().nullable(),
      ts: p.timestamp("microsecond", "UTC"),
    });

    const buf = writeParquetToBufferSync(
      events,
      [
        { id: 10n, city: "Seoul", ts: new Date("2025-01-01T00:00:00Z") },
        { id: 20n, city: null, ts: new Date("2025-01-02T00:00:00Z") },
        { id: 30n, city: "Busan", ts: new Date("2025-01-03T00:00:00Z") },
      ],
      { compression: "zstd" },
    );

    // 1. TypedSchema + ColumnBatch[] + sliced ColumnBatch from @par1/reader -> @par1/writer.
    const batches = await readerMod.readParquet(buf, { requestedSchema: events, batchSize: 2 });
    assert.equal(batches.length, 2);

    const rewrittenFromBatches = await writeParquetToBuffer(events, batches);
    const rowsFromBatches = await readerMod.readParquetRows(rewrittenFromBatches, {
      requestedSchema: events,
    });
    assert.equal(rowsFromBatches.length, 3);
    assert.equal(rowsFromBatches[0].id, 10n);
    assert.equal(rowsFromBatches[1].city, null);
    assert.equal(rowsFromBatches[2].city, "Busan");

    const slicedBuf = await writeParquetToBuffer(events, batches[0].slice(1, 1));
    const slicedRows = await readerMod.readParquetRows(slicedBuf, { requestedSchema: events });
    assert.equal(slicedRows.length, 1);
    assert.equal(slicedRows[0].id, 20n);
    assert.equal(slicedRows[0].city, null);

    // 2. Async ParquetScan -> @par1/writer.
    const asyncFile = await readerMod.openParquet(buf, { requestedSchema: events });
    try {
      const scanOut = await writeParquetToBuffer(asyncFile.schema, asyncFile.scan({ batchSize: 1 }));
      assert.equal(readerMod.readMetadataSync(scanOut).numRows, 3);
    } finally {
      await asyncFile.close();
    }

    // 3. SyncParquetScan -> @par1/writer sync buffer writer.
    const syncFile = readerMod.openParquetSync(buf, { requestedSchema: events });
    try {
      const syncScanOut = writeParquetToBufferSync(syncFile.schema, syncFile.scan({ batchSize: 1 }));
      assert.equal(readerMod.readMetadataSync(syncScanOut).numRows, 3);
    } finally {
      syncFile.close();
    }

    // 3b. Cross-package geospatial schema, geospatialStatistics, and bboxIntersects pruning.
    const wkbPoint = (x, y) => {
      const b = new ArrayBuffer(21);
      const v = new DataView(b);
      v.setUint8(0, 1);
      v.setUint32(1, 1, true);
      v.setFloat64(5, x, true);
      v.setFloat64(13, y, true);
      return new Uint8Array(b);
    };
    const geoSchema = p.schema({
      id: p.int32(),
      geom: p.geometry({ crs: "OGC:CRS84" }).nullable(),
    });
    const geoBuf = writeParquetToBufferSync(
      geoSchema,
      [
        { id: 1, geom: wkbPoint(126.98, 37.57) },
        { id: 2, geom: wkbPoint(-74.0, 40.71) },
      ],
      { maxRowGroupRows: 1 },
    );
    const geoMeta = readerMod.readMetadataSync(geoBuf);
    assert.deepEqual(geoMeta.rowGroups[0].columns[1].geospatialStatistics, {
      bbox: { xmin: 126.98, xmax: 126.98, ymin: 37.57, ymax: 37.57 },
      geospatialTypes: [1],
    });
    const geoRows = await readerMod.readParquetRows(geoBuf, {
      requestedSchema: geoSchema,
      filter: readerMod.col("geom").bboxIntersects({ xmin: 126, xmax: 128, ymin: 37, ymax: 38 }),
    });
    assert.equal(geoRows.length, 1);
    assert.equal(geoRows[0].id, 1);
    assert.deepEqual(geoRows[0].geom, wkbPoint(126.98, 37.57));

    // Cross-package raw Binary requestedSchema still supports bboxIntersects via Parquet logical type.
    const rawBinReq = p.schema({ id: p.int32(), geom: p.binary().nullable() });
    const rawBinRows = await readerMod.readParquetRows(geoBuf, {
      requestedSchema: rawBinReq,
      columns: ["id"],
      filter: readerMod.col("geom").bboxIntersects({ xmin: 126, xmax: 128, ymin: 37, ymax: 38 }),
    });
    assert.deepEqual(rawBinRows, [{ id: 1 }]);

    // Cross-package @par1/reader ColumnBatch -> @par1/writer enforces geospatial compatibility.
    const geogSchema = p.schema({
      id: p.int32(),
      geom: p.geography({ crs: "OGC:CRS84", algorithm: "karney" }).nullable(),
    });
    const geogBuf = writeParquetToBufferSync(geogSchema, [{ id: 1, geom: wkbPoint(126.98, 37.57) }]);
    const geogBatches = await readerMod.readParquet(geogBuf);
    assert.throws(
      () => writeParquetToBufferSync(geoSchema, geogBatches),
      (err) => isParquetError(err) && err.code === "invalid-input",
    );
    const geogAliasSchema = p.schema({
      id: p.int32(),
      geom: p.geography({ crs: "EPSG:4326", algorithm: "karney" }).nullable(),
    });
    assert.equal(
      readerMod.readMetadataSync(writeParquetToBufferSync(geogAliasSchema, geogBatches)).numRows,
      1,
    );

    // 4. High-concurrency (> 64 simultaneous Range GET failures in one step) still preserves
    // exact ParquetError code and cause without evicting earlier fetch errors.
    // Projecting every even column out of 200 creates 100 non-contiguous byte ranges separated
    // by unselected odd columns so coalesceGap: 0 emits 100 distinct fetches in a single step.
    const wideFields = {};
    const wideCols = {};
    const selectedCols = [];

    for (let i = 0; i < 200; i += 1) {
      wideFields[`c${i}`] = p.int32();
      wideCols[`c${i}`] = new Int32Array([i, i + 1, i + 2, i + 3]);
      if (i % 2 === 0) selectedCols.push(`c${i}`);
    }

    const wideSchema = p.schema(wideFields);
    const wideBuf = writeParquetToBufferSync(wideSchema, wideCols, {
      compression: "uncompressed",
    });

    const highConcurrencyCause = new Error("origin 100-way failure");
    let fetchCount = 0;
    const wideSource = {
      byteLength: wideBuf.byteLength,
      async readSuffix(length) {
        const start = Math.max(0, wideBuf.byteLength - length);
        return { fileSize: wideBuf.byteLength, data: wideBuf.subarray(start) };
      },

      async readAt() {
        fetchCount += 1;
        throw new readerMod.ParquetError("invalid-input", `failed fetch #${fetchCount}`, {
          cause: highConcurrencyCause,
        });
      },
    };

    const wideFile = await readerMod.openParquet(wideSource, {
      ioHints: { coalesceGap: 0, maxCoalesceBytes: 1, concurrency: 100 },
    });
    try {
      await assert.rejects(
        () =>
          wideFile
            .scan({
              columns: selectedCols,
              ioHints: { coalesceGap: 0, maxCoalesceBytes: 1, concurrency: 100 },
            })
            .nextBatch(),
        (err) =>
          isParquetError(err) &&
          err.code === "invalid-input" &&
          err.cause === highConcurrencyCause,
      );
      assert.ok(fetchCount >= 80, `Expected >=80 concurrent fetches, got ${fetchCount}`);
    } finally {
      await wideFile.close();
    }
  });

  it("emits zero reader or data modules in dist/ and maintains an acyclic import graph", () => {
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
        rel.includes("engine/reader/") ||
          rel.includes("engine/data/") ||
          rel.includes("reader-types"),
        false,
        `@par1/writer dist/ must not emit reader/data artifact ${rel}`,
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
          assert.fail(`Circular runtime import detected in @par1/writer dist/: ${cycle.join(" -> ")}`);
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
