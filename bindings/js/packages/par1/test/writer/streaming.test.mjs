import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { pathToFileURL } from "node:url";
import {
  ParquetError,
  createParquetWriter,
  p,
  readMetadataSync,
  readParquetRows,
  schema,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";
import { concatChunks } from "../fixtures/paths.mjs";

describe("@par1/par1 writer streaming & chunking", () => {
  it("streams chunks to direct WritableStream and local files via createParquetWriter", async () => {
    const s = schema({
      id: p.int32(),
      payload: p.utf8().nullable(),
    });

    // Direct WritableStream + invalid option must not lock stream.
    const badStream = new WritableStream({ write() {} });
    await assert.rejects(
      () => createParquetWriter(badStream, s, { compression: "snappy", compressionLevel: 5 }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.equal(badStream.locked, false);

    const directChunks = [];
    const directWritable = new WritableStream({
      write(chunk) {
        directChunks.push(chunk.slice());
      },
    });

    const directWriter = await createParquetWriter(directWritable, s, {
      compression: "zstd",
      maxRowGroupRows: 500,
      chunkBytes: 1024,
      createdBy: "par1-js-stream-test",
    });

    for (let b = 0; b < 4; b += 1) {
      const ids = new Int32Array(500);
      const payloads = new Array(500);
      for (let i = 0; i < 500; i += 1) {
        ids[i] = b * 500 + i;
        payloads[i] = i % 7 === 0 ? null : `row-${b}-${i}-abcdefghij`;
      }
      await directWriter.writeColumns({ id: ids, payload: payloads });
    }

    directWriter.appendMetadata("streamed", "yes");
    const result = await directWriter.close();

    // Idempotent close returns same WriteResult.
    const result2 = await directWriter.close();
    assert.deepEqual(result2, result);
    assert.equal(result.numRows, 2000);
    assert.equal(result.numRowGroups, 4);
    assert.ok(directChunks.length >= 2);

    const assembled = concatChunks(directChunks);
    assert.equal(assembled.byteLength, result.bytesWritten);

    const meta = readMetadataSync(assembled);
    assert.equal(meta.numRows, 2000);
    assert.equal(meta.numRowGroups, 4);
    assert.equal(meta.createdBy, "par1-js-stream-test");
    assert.equal(meta.keyValueMetadata["streamed"], "yes");

    // Local file path + file URL + AsyncIterable writeParquet
    const tmpDir = mkdtempSync(join(tmpdir(), "par1-js-writer-"));
    try {
      const outPath = join(tmpDir, "out.parquet");

      async function* rowGen() {
        for (let i = 0; i < 10; i += 1) {
          yield { id: i, payload: i % 2 === 0 ? `v${i}` : null };
        }
      }

      const res = await writeParquet(pathToFileURL(outPath), s, rowGen(), {
        compression: "snappy",
      });
      assert.equal(res.numRows, 10);

      const readBack = await readParquetRows(outPath);
      assert.equal(readBack.length, 10);
      assert.equal(readBack[0].id, 0);
      assert.equal(readBack[1].payload, null);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("streams AsyncIterable rows and columnar batches across nested list, binary, map, and struct schemas", async () => {
    // Direct columnar map vs AsyncIterable row stream are always unambiguous on nested nullable lists.
    const listSchema = schema({ items: p.list(p.int32().nullable()).nullable() });
    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(listSchema, { items: [] })),
      [],
    );
    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(listSchema, { items: [null, null] })),
      [{ items: null }, { items: null }],
    );

    async function* nestedListRows() {
      yield { items: [] };
      yield { items: [null, null] };
    }
    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(listSchema, nestedListRows())),
      [{ items: [] }, { items: [null, null] }],
    );

    // Schema starting with binary column in AsyncIterable (rows) and withParquetWriter (columnar).
    const binSchema = schema({ payload: p.binary() });
    async function* binRows() {
      yield { payload: new Uint8Array([1, 2]) };
      yield { payload: new Uint8Array([3, 4, 5]) };
    }

    const binRead1 = await readParquetRows(await writeParquetToBuffer(binSchema, binRows()));
    assert.deepEqual(
      binRead1.map((r) => Array.from(r.payload)),
      [[1, 2], [3, 4, 5]],
    );

    const binChunks = [];
    const binRes = await withParquetWriter(
      { write(c) { binChunks.push(c.slice()); } },
      binSchema,
      async (w) => {
        await w.writeColumns({ payload: [new Uint8Array([9, 8]), new Uint8Array([7])] });
      },
    );
    assert.equal(binRes.numRows, 2);
    const binRead2 = await readParquetRows(concatChunks(binChunks));
    assert.deepEqual(
      binRead2.map((r) => Array.from(r.payload)),
      [[9, 8], [7]],
    );

    // Streaming mixed row + columnar writes explicitly through withParquetWriter.
    const mapSchema = schema({ m: p.map(p.utf8(), p.int32()) });
    const mapChunks = [];
    await withParquetWriter(
      { write(c) { mapChunks.push(c.slice()); } },
      mapSchema,
      async (w) => {
        await w.writeRows([{ m: new Map([["a", 1]]) }]);
        await w.writeColumns({ m: [new Map([["b", 2]]), new Map([["c", 3]])] });
      },
    );

    const mapRead = await readParquetRows(concatChunks(mapChunks));
    assert.equal(mapRead.length, 3);
    assert.equal(mapRead[0].m.get("a"), 1);
    assert.equal(mapRead[1].m.get("b"), 2);
    assert.equal(mapRead[2].m.get("c"), 3);

    // AsyncIterable yielding struct rows with a "values" field and list<binary> rows.
    const structValuesSchema = schema({
      metric: p.struct({ name: p.utf8(), values: p.list(p.int32()) }),
    });
    async function* structRows() {
      yield { metric: { name: "cpu", values: [1, 2] } };
      yield { metric: { name: "mem", values: [3] } };
    }
    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(structValuesSchema, structRows())),
      [
        { metric: { name: "cpu", values: [1, 2] } },
        { metric: { name: "mem", values: [3] } },
      ],
    );

    const listBinSchema = schema({ blobs: p.list(p.binary()) });
    async function* listBinRows() {
      yield { blobs: [new Uint8Array([1, 2]), new Uint8Array([3])] };
    }
    const lbOut = await readParquetRows(await writeParquetToBuffer(listBinSchema, listBinRows()));
    assert.equal(lbOut.length, 1);
    assert.deepEqual(
      lbOut[0].blobs.map((b) => Array.from(b)),
      [[1, 2], [3]],
    );
  });

  it("streams large writeColumns batches across chunk boundaries with long and NUL UTF-8 strings", async () => {
    const s = schema({
      id: p.int64(),
      score: p.float64().nullable(),
      label: p.utf8().nullable(),
      large_label: p.largeUtf8().nullable(),
    });

    const n = 20_000;
    const ids = new BigInt64Array(n);
    const scores = new Float64Array(n);
    const scoreValid = new Uint8Array((n + 7) >>> 3);
    const labels = new Array(n);
    const largeLabels = new Array(n);
    const longUtf8 = "서울-".repeat(120) + "🚀"; // > 800 UTF-8 bytes, triggers >256B N-API resize path
    const nulStr = "before\0after";

    for (let i = 0; i < n; i += 1) {
      ids[i] = BigInt(i);
      if (i % 5 !== 0) {
        scores[i] = i * 0.5;
        scoreValid[i >>> 3] |= 1 << (i & 7);
      }

      if (i === 0) {
        labels[i] = longUtf8;
        largeLabels[i] = nulStr;
      } else if (i === 16_384) {
        labels[i] = nulStr;
        largeLabels[i] = longUtf8;
      } else if (i % 7 === 0) {
        labels[i] = null;
        largeLabels[i] = null;
      } else {
        labels[i] = `row-${i}`;
        largeLabels[i] = `big-${i}`;
      }
    }

    const cols = {
      id: ids,
      score: { values: scores, validity: scoreValid },
      label: labels,
      large_label: largeLabels,
    };

    for (const bytes of [
      await writeParquetToBuffer(s, cols, { maxRowGroupRows: 16_384, compression: "zstd" }),
      writeParquetToBufferSync(s, cols, { maxRowGroupRows: 16_384, compression: "snappy" }),
    ]) {
      const meta = readMetadataSync(bytes);
      assert.equal(meta.numRows, n);
      assert.equal(meta.numRowGroups, 2);

      const rows = await readParquetRows(bytes, { int64: "bigint" });
      assert.equal(rows.length, n);
      assert.equal(rows[0].label, longUtf8);
      assert.equal(rows[0].large_label, nulStr);
      assert.equal(rows[0].score, null);
      assert.equal(rows[1].score, 0.5);
      assert.equal(rows[16_384].id, 16_384n);
      assert.equal(rows[16_384].label, nulStr);
      assert.equal(rows[16_384].large_label, longUtf8);
      assert.equal(rows[16_387].label, null);
      assert.equal(rows[n - 1].id, BigInt(n - 1));
    }

    // Explicit validity on jsStrings across chunk boundaries skips masked-out non-string slots.
    const strMask = new Array(n).fill(true);
    strMask[16_384] = false;
    const maskedLabels = Array.from({ length: n }, (_, i) => (i === 0 ? longUtf8 : `row-${i}`));
    maskedLabels[16_384] = 12345;

    const maskedBytes = await writeParquetToBuffer(
      schema({ s: p.utf8().nullable() }),
      { s: { values: maskedLabels, validity: strMask } },
      { maxRowGroupRows: 16_384 },
    );
    const maskedOut = await readParquetRows(maskedBytes);
    assert.equal(maskedOut[16_384].s, null);
    assert.equal(maskedOut[0].s, longUtf8);
  });

  it("handles prototype-named fields, Proxy string arrays, and 251-257B UTF-8 boundaries", async () => {
    const protoSchema = schema({
      toString: p.utf8().nullable(),
      valueOf: p.int32().nullable(),
      format: p.utf8().nullable(),
      id: p.int32(),
    });

    class RowModel {
      constructor(id) {
        this.id = id;
      }
      format() {
        return "should-not-leak";
      }
    }

    const protoBytes = writeParquetToBufferSync(protoSchema, [
      { id: 1 },
      { id: 2, toString: "ok", valueOf: 42 },
      new RowModel(3),
    ]);
    assert.deepEqual(await readParquetRows(protoBytes), [
      { toString: null, valueOf: null, format: null, id: 1 },
      { toString: "ok", valueOf: 42, format: null, id: 2 },
      { toString: null, valueOf: null, format: null, id: 3 },
    ]);

    const proxyStrs = new Proxy(["alpha", null, "서울"], {});
    const proxyBytes = writeParquetToBufferSync(schema({ s: p.utf8().nullable() }), {
      s: proxyStrs,
    });
    assert.deepEqual(await readParquetRows(proxyBytes), [
      { s: "alpha" },
      { s: null },
      { s: "서울" },
    ]);

    // 251..257-byte boundary strings (including 4-byte emoji at byte 252) round-trip accurately.
    const boundaryStrs = [
      "a".repeat(251),
      "a".repeat(252) + "🚀",
      "a".repeat(255),
      "a".repeat(256),
      "a".repeat(257),
    ];
    const bBytes = writeParquetToBufferSync(schema({ s: p.utf8() }), { s: boundaryStrs });
    assert.deepEqual(
      (await readParquetRows(bBytes)).map((r) => r.s),
      boundaryStrs,
    );
  });

  it("commits on success and aborts preserving original errors in withParquetWriter", async () => {
    const s = schema({ id: p.int32(), text: p.utf8() });
    const scopedChunks = [];
    const scopedOkRes = await withParquetWriter(
      {
        write(chunk) {
          scopedChunks.push(chunk.slice());
        },
      },
      s,
      { compression: "zstd" },
      async (writer) => {
        await writer.writeRows([{ id: 7, text: "committed" }]);
      },
    );

    assert.equal(scopedOkRes.numRows, 1);
    assert.deepEqual(await readParquetRows(concatChunks(scopedChunks)), [
      { id: 7, text: "committed" },
    ]);

    let scopedClosed = false;
    let scopedAborted = false;
    const upstreamErr = new Error("upstream failed");

    await assert.rejects(
      () =>
        withParquetWriter(
          {
            write() {},
            close() {
              scopedClosed = true;
            },
            abort() {
              scopedAborted = true;
            },
          },
          s,
          async (writer) => {
            await writer.writeRows([{ id: 1, text: "partial" }]);
            throw upstreamErr;
          },
        ),
      (err) => err === upstreamErr,
    );

    assert.equal(scopedAborted, true);
    assert.equal(scopedClosed, false);
  });
});
