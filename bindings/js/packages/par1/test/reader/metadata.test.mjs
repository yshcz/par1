import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { pathToFileURL } from "node:url";
import {
  ParquetError,
  openParquet,
  openParquetSync,
  p,
  readMetadata,
  readMetadataSync,
  readParquet,
  readParquetRows,
  schema,
} from "@par1/par1/reader";
import { writeParquetToBufferSync } from "@par1/par1/writer";
import { EMBEDDINGS_PATH, SAMPLE_BYTES, SAMPLE_PATH } from "../fixtures/paths.mjs";

describe("@par1/par1 reader metadata & open options", () => {
  it("reads metadata across path, file URL, Uint8Array, sync, and lazy footer modes", async () => {
    const pathMeta = await readMetadata(SAMPLE_PATH);
    const urlMeta = await readMetadata(pathToFileURL(SAMPLE_PATH));
    const bufMeta = await readMetadata(SAMPLE_BYTES);
    const syncMeta = readMetadataSync(SAMPLE_BYTES);

    for (const meta of [pathMeta, urlMeta, bufMeta, syncMeta]) {
      assert.equal(meta.numRows, 40);
      assert.equal(meta.numRowGroups, 2);
      assert.equal(meta.fileSize, SAMPLE_BYTES.byteLength);
      assert.equal(meta.keyValueMetadata["fixture"], "sample-v1");
      assert.equal(meta.schema.fields.length, 13);
      assert.equal(meta.rowGroups.length, 2);
      assert.equal(meta.rowGroups[0].numRows, 20);
      assert.ok(Array.isArray(meta.rowGroups[0].columns));
      assert.equal(meta.rowGroups[0].columns[0].hasBloomFilter, true);
      assert.equal(meta.rowGroups[0].columns[0].hasOffsetIndex, true);
      assert.equal(meta.rowGroups[0].columns[0].hasColumnIndex, true);
      assert.equal(meta.rowGroups[0].columns[0].compression, "zstd");
    }

    const lazyMeta = await readMetadata(SAMPLE_PATH, { footerMode: "lazy" });
    assert.equal(lazyMeta.numRows, 40);
    assert.equal(lazyMeta.rowGroups[0].columns, undefined);
  });

  it("transfers zero-copy large embedding buffers with schemaHint", async () => {
    const embeddingHint = {
      fields: [
        {
          name: "vec",
          nullable: false,
          type: {
            kind: "fixed-size-list",
            size: 16,
            item: { name: "item", nullable: false, type: { kind: "float32" } },
          },
        },
      ],
    };

    // Keep multiple batches with >= 16 KiB external ArrayBuffers live at once.
    const batches = await readParquet(EMBEDDINGS_PATH, {
      batchSize: 256,
      schemaHint: embeddingHint,
    });
    assert.equal(batches.length, 2);

    let totalRows = 0;
    for (const batch of batches) {
      totalRows += batch.numRows;
      const vecCol = batch.column("vec");
      assert.equal(vecCol.kind, "fixedSizeList");
      assert.equal(vecCol.listSize, 16);
      assert.equal(vecCol.values.kind, "primitive");
      assert.ok(vecCol.values.values instanceof Float32Array);
      assert.equal(vecCol.values.values.length, batch.numRows * 16);
      assert.ok(vecCol.values.values.byteLength >= 16 * 1024);
    }

    assert.equal(totalRows, 512);
    const row0 = batches[0].column("vec").at(0);
    assert.ok(row0 instanceof Float32Array);
    assert.equal(row0[0], 0);
    assert.equal(row0[15], 7.5);
    // Mutating an exclusively transferred JS external ArrayBuffer is safe.
    row0[0] = 42;
    assert.equal(batches[0].column("vec").at(0)[0], 42);
  });

  it("round-trips file.schema into requestedSchema and validates naive timestamp timezone mismatch", async () => {
    const meta = await readMetadata(SAMPLE_PATH);

    const reqRows = await readParquetRows(SAMPLE_PATH, {
      requestedSchema: meta.schema,
      pageIndex: "required",
      utf8Mode: "strict",
      forceViewTypes: true,
      limit: 3,
      int64: "number",
    });

    assert.equal(reqRows.length, 3);
    assert.equal(reqRows[0].id, 1);
    assert.equal(reqRows[1].created_at, 1_735_689_601_000_000n);

    const naiveSchema = {
      fields: [
        { name: "id", nullable: false, type: { kind: "int64" } },
        {
          name: "created_at",
          nullable: true,
          type: { kind: "timestamp", unit: "microsecond", timezone: null },
        },
      ],
    };

    await assert.rejects(
      () => openParquet(SAMPLE_PATH, { requestedSchema: naiveSchema }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes("Timestamp(Microsecond, None)"),
    );
  });

  it("applies openParquet ioHints over source.hints on subsequent file.scan() calls", async () => {
    const wideFields = {};
    const wideCols = {};
    const evenCols = [];

    for (let i = 0; i < 10; i += 1) {
      wideFields[`c${i}`] = p.int32();
      wideCols[`c${i}`] = new Int32Array([i, i + 1, i + 2, i + 3]);
      if (i % 2 === 0) evenCols.push(`c${i}`);
    }

    const wideBuf = writeParquetToBufferSync(schema(wideFields), wideCols, {
      compression: "uncompressed",
    });

    let scanReadAtCalls = 0;
    const hintedSource = {
      byteLength: wideBuf.byteLength,
      hints: { coalesceGap: 1_048_576, maxCoalesceBytes: 1_048_576 },

      async readSuffix(length) {
        const start = Math.max(0, wideBuf.byteLength - length);
        return { fileSize: wideBuf.byteLength, data: wideBuf.subarray(start) };
      },

      async readAt(offset, length) {
        scanReadAtCalls += 1;
        return wideBuf.subarray(offset, offset + length);
      },
    };

    const openHintFile = await openParquet(hintedSource, {
      ioHints: { coalesceGap: 0, maxCoalesceBytes: 1 },
    });
    const scanBatches = [];
    try {
      for await (const b of openHintFile.scan({ columns: evenCols })) {
        scanBatches.push(b);
      }
    } finally {
      await openHintFile.close();
    }

    assert.equal(scanBatches.reduce((sum, b) => sum + b.numRows, 0), 4);
    assert.equal(
      scanReadAtCalls,
      5,
      `Expected openParquet ioHints (coalesceGap=0) to override source.hints and emit 5 fetches, got ${scanReadAtCalls}`,
    );
  });

  it("rejects unknown option keys at runtime across reader and batch entrypoints", async () => {
    const s = schema({ id: p.int64() });
    const buf = writeParquetToBufferSync(s, [{ id: 1n }, { id: 2n }]);

    // Variable-held typo options must fail loudly instead of returning unfiltered rows.
    const typoOpts = { requestedSchema: s, filters: { id: 2 } };
    await assert.rejects(
      () => readParquetRows(buf, typoOpts),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"filters"'),
    );
    await assert.rejects(
      () => readParquetRows(buf, { requestedSchema: s, int64s: "string" }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"int64s"'),
    );
    await assert.rejects(
      () => readParquet(buf, { filters: { id: 2 } }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"filters"'),
    );
    await assert.rejects(
      () => openParquet(buf, { suffixPrefetchBytes: 256 }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"suffixPrefetchBytes"'),
    );
    await assert.rejects(
      () => readMetadata(buf, { badOpt: true }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"badOpt"'),
    );
    assert.throws(
      () => openParquetSync(buf, { signal: new AbortController().signal }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"signal"'),
    );
    assert.throws(
      () => readMetadataSync(buf, { signal: new AbortController().signal }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"signal"'),
    );

    const file = await openParquet(buf, { requestedSchema: s });
    try {
      assert.throws(
        () => file.scan({ filters: { id: 2 } }),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          err.message.includes('"filters"'),
      );
    } finally {
      await file.close();
    }

    const syncFile = openParquetSync(buf, { requestedSchema: s });
    try {
      assert.throws(
        () => syncFile.scan({ signal: new AbortController().signal }),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          err.message.includes('"signal"'),
      );
    } finally {
      syncFile.close();
    }

    const [batch] = await readParquet(buf, { requestedSchema: s });
    assert.ok(batch !== undefined);
    assert.throws(
      () => batch.toRows({ int64s: "string" }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"int64s"'),
    );
    // batch.rows() validates eagerly on invocation before the iterator is stepped.
    assert.throws(
      () => batch.rows({ timestamp: "date" }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"timestamp"'),
    );
  });

  it("snapshots prototype and own option getters once across reader, batch, and writer", async () => {
    const s = schema({ id: p.int64() });

    let writeCompReads = 0;
    class CustomWriteOpts {
      get compression() {
        writeCompReads += 1;
        return "zstd";
      }
      debugHelper() {
        return "ignored prototype method";
      }
    }

    const buf = writeParquetToBufferSync(s, [{ id: 1n }, { id: 2n }], new CustomWriteOpts());
    assert.equal(writeCompReads, 1);
    assert.equal(readMetadataSync(buf).rowGroups[0].columns[0].compression, "zstd");

    let filterReads = 0;
    let int64Reads = 0;
    class CustomReadOpts {
      constructor() {
        this.requestedSchema = s;
      }
      get filter() {
        filterReads += 1;
        return { id: 2n };
      }
      get int64() {
        int64Reads += 1;
        return "string";
      }
      helperMethod() {
        return "ignored prototype method";
      }
    }

    const classRows = await readParquetRows(buf, new CustomReadOpts());
    assert.deepEqual(classRows, [{ id: "2" }]);
    assert.equal(filterReads, 1);
    assert.equal(int64Reads, 1);

    // Own getters on a plain object must also be read once, not once per stage.
    let ownFilterReads = 0;
    let ownInt64Reads = 0;
    const plainGetterOpts = {
      requestedSchema: s,
      get filter() {
        ownFilterReads += 1;
        return { id: 1n };
      },
      get int64() {
        ownInt64Reads += 1;
        return "string";
      },
    };
    assert.deepEqual(await readParquetRows(buf, plainGetterOpts), [{ id: "1" }]);
    assert.equal(ownFilterReads, 1);
    assert.equal(ownInt64Reads, 1);

    // Prototype getters on ColumnBatch.toRows() and rows() are also snapshotted once.
    const [batch] = await readParquet(buf, { requestedSchema: s });
    let batchInt64Reads = 0;
    class BatchMatOpts {
      get int64() {
        batchInt64Reads += 1;
        return "string";
      }
    }
    assert.deepEqual(batch.toRows(new BatchMatOpts()), [{ id: "1" }, { id: "2" }]);
    assert.equal(batchInt64Reads, 1);
    assert.deepEqual([...batch.rows(new BatchMatOpts())], [{ id: "1" }, { id: "2" }]);
    assert.equal(batchInt64Reads, 2);
  });
});
