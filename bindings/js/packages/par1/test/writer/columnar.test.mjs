import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  col,
  createParquetWriter,
  openParquet,
  openParquetSync,
  p,
  readMetadataSync,
  readParquet,
  readParquetRows,
  schema,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";
import { packColumnView } from "../../dist/engine/writer/pack/view.js";
import { SAMPLE_PATH, concatChunks } from "../fixtures/paths.mjs";

describe("@par1/par1 writer columnar & batch pass-through", () => {
  it("supports flat TypedArray embeddings, nested per-column options, Bloom filters, and pruning", async () => {
    const s = schema({
      id: p.int64(),
      category: p.utf8(),
      embedding: p.fixedList(p.float32(), 8),
      nested: p.struct({
        code: p.int32(),
        tag: p.utf8(),
      }),
    });

    const n = 200;
    const ids = new BigInt64Array(n);
    const cats = new Array(n);
    const emb = new Float32Array(n * 8);
    const nested = new Array(n);

    for (let i = 0; i < n; i += 1) {
      ids[i] = BigInt(i + 1);
      cats[i] = `cat_${i % 10}`;
      nested[i] = { code: i, tag: `t_${i % 5}` };
      for (let d = 0; d < 8; d += 1) {
        emb[i * 8 + d] = i + d * 0.25;
      }
    }

    const buf = await writeParquetToBuffer(
      s,
      { id: ids, category: cats, embedding: emb, nested },
      {
        maxRowGroupRows: 50,
        compression: "snappy",
        columns: {
          id: {
            dictionary: false,
            encoding: "delta-binary-packed",
            bloomFilter: { fpp: 0.01, ndv: 50 },
          },
          embedding: {
            compression: "zstd",
            compressionLevel: 3,
          },
          nested: {
            compression: "zstd",
          },
          "nested.code": {
            dictionary: false,
            bloomFilter: true,
          },
        },
      },
    );

    const meta = readMetadataSync(buf);
    assert.equal(meta.numRows, 200);
    assert.equal(meta.numRowGroups, 4);
    assert.equal(meta.rowGroups[0].columns[0].hasBloomFilter, true);

    // Verify per-column overrides resolved nested leaf paths and merged overlapping group+leaf overrides.
    assert.equal(meta.rowGroups[0].columns[1].compression, "snappy");
    assert.equal(meta.rowGroups[0].columns[2].compression, "zstd");
    assert.equal(meta.rowGroups[0].columns[3].compression, "zstd");
    assert.equal(meta.rowGroups[0].columns[3].hasBloomFilter, true);
    assert.equal(meta.rowGroups[0].columns[4].compression, "zstd");

    // Unknown column override key must be rejected.
    assert.throws(
      () =>
        writeParquetToBufferSync(
          s,
          { id: ids, category: cats, embedding: emb, nested },
          { columns: { nonexistent: { compression: "zstd" } } },
        ),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const file = await openParquet(buf);
    try {
      const scan = file.scan({
        columns: ["id", "embedding"],
        filter: col("id").eq(175),
      });
      const found = [];

      for await (const batch of scan) {
        found.push(...batch.toRows({ int64: "number" }));
      }

      assert.equal(found.length, 1);
      assert.equal(found[0].id, 175);
      assert.deepEqual(
        Array.from(found[0].embedding),
        [174, 174.25, 174.5, 174.75, 175, 175.25, 175.5, 175.75],
      );
      assert.equal(scan.metrics().rowGroupsPruned, 3);
      assert.equal(scan.metrics().rowGroupsRead, 1);
    } finally {
      await file.close();
    }
  });

  it("supports writeBatch pass-through including sliced batches", async () => {
    const srcFile = await openParquet(SAMPLE_PATH);
    try {
      const chunks = [];
      const writer = await createParquetWriter(
        { write(c) { chunks.push(c.slice()); } },
        srcFile.schema,
        { compression: "zstd", parallelColumns: true, maxRowGroupRows: 20 },
      );
      try {
        for await (const batch of srcFile.scan({ batchSize: 12 })) {
          await writer.writeBatch(batch);
        }

        await writer.flushRowGroup();
        assert.equal(writer.metrics().rowsWritten, 40);

        const res = await writer.close();
        assert.equal(res.numRows, 40);
      } finally {
        await writer[Symbol.asyncDispose]();
      }

      const outBytes = concatChunks(chunks);
      const expected = await readParquetRows(SAMPLE_PATH, {
        int64: "bigint",
        timestamps: "bigint",
      });
      const actual = await readParquetRows(outBytes, {
        int64: "bigint",
        timestamps: "bigint",
      });
      assert.deepEqual(actual, expected);

      // Sliced batch pass-through (non-zero offset on utf8, lists, structs, maps).
      const slicedChunks = [];
      const slicedWriter = await createParquetWriter(
        { write(c) { slicedChunks.push(c.slice()); } },
        srcFile.schema,
      );

      for await (const batch of srcFile.scan({ batchSize: 40 })) {
        await slicedWriter.writeBatch(batch.slice(5, 13));
      }

      await slicedWriter.close();
      const slicedActual = await readParquetRows(concatChunks(slicedChunks), {
        int64: "bigint",
        timestamps: "bigint",
      });
      assert.deepEqual(slicedActual, [...expected.slice(5, 18), ...expected.slice(25, 38)]);
    } finally {
      await srcFile.close();
    }
  });

  it("splits parallelColumns batches by maxRowGroupRows, cross-batch boundaries, and maxRowGroupBytes", async () => {
    const s = schema({ id: p.int32(), tag: p.utf8() });
    const ids200 = new Int32Array(200);
    const tags200 = new Array(200);

    for (let i = 0; i < 200; i += 1) {
      ids200[i] = i;
      tags200[i] = `t${i}`;
    }

    // Single large batch splitting: 200 rows / 50 maxRowGroupRows => 4 RGs
    const split200 = await writeParquetToBuffer(
      s,
      { id: ids200, tag: tags200 },
      { parallelColumns: true, maxRowGroupRows: 50 },
    );
    const meta200 = readMetadataSync(split200);
    assert.equal(meta200.numRows, 200);
    assert.equal(meta200.numRowGroups, 4);
    assert.deepEqual(
      meta200.rowGroups.map((rg) => rg.numRows),
      [50, 50, 50, 50],
    );

    // Cross-batch splitting: 60 + 60 with maxRowGroupRows 100 => [100, 20]
    const splitChunks = [];
    const pw = await createParquetWriter(
      { write(c) { splitChunks.push(c.slice()); } },
      s,
      { parallelColumns: true, maxRowGroupRows: 100 },
    );

    await pw.writeColumns({ id: ids200.subarray(0, 60), tag: tags200.slice(0, 60) });
    await pw.writeColumns({ id: ids200.subarray(60, 120), tag: tags200.slice(60, 120) });
    await pw.writeColumns({ id: new Int32Array(0), tag: [] });
    await pw.close();

    const split120Bytes = concatChunks(splitChunks);
    const meta120 = readMetadataSync(split120Bytes);
    assert.equal(meta120.numRows, 120);
    assert.equal(meta120.numRowGroups, 2);
    assert.deepEqual(
      meta120.rowGroups.map((rg) => rg.numRows),
      [100, 20],
    );

    const rows120 = await readParquetRows(split120Bytes);
    assert.equal(rows120.length, 120);
    assert.equal(rows120[0].id, 0);
    assert.equal(rows120[119].id, 119);
    assert.equal(rows120[119].tag, "t119");

    // Honors maxRowGroupBytes on a single batch with maxRowGroupRows: null.
    const bigStrings = Array.from({ length: 400 }, (_, i) => `val-${i}-${"x".repeat(64)}`);
    const ids400 = Int32Array.from({ length: 400 }, (_, i) => i);
    const splitBytes = await writeParquetToBuffer(
      s,
      { id: ids400, tag: bigStrings },
      {
        parallelColumns: true,
        compression: "uncompressed",
        maxRowGroupRows: null,
        maxRowGroupBytes: 4096,
      },
    );

    const metaBytes = readMetadataSync(splitBytes);
    assert.equal(metaBytes.numRows, 400);
    assert.ok(metaBytes.numRowGroups >= 2);
  });

  it("passes ColumnBatch[], SyncParquetScan, AsyncIterable<ColumnBatch>, and mixed iterables through all writers", async () => {
    const simpleSchema = schema({
      id: p.int64().nullable(),
      label: p.string().nullable(),
    });
    const expectedRows = [
      { id: 1n, label: "a" },
      { id: 2n, label: null },
      { id: 3n, label: "c" },
      { id: null, label: "d" },
      { id: 5n, label: "e" },
    ];

    const srcBuf = writeParquetToBufferSync(simpleSchema, expectedRows);
    const batches = await readParquet(srcBuf, { batchSize: 2 });
    assert.equal(batches.length, 3);

    // ColumnBatch[] -> writeParquet, writeParquetToBuffer, writeParquetToBufferSync
    const asyncSinkChunks = [];
    const writeRes = await writeParquet(
      { write(chunk) { asyncSinkChunks.push(chunk.slice()); } },
      simpleSchema,
      batches,
    );
    assert.equal(writeRes.numRows, 5);
    assert.deepEqual(await readParquetRows(concatChunks(asyncSinkChunks)), expectedRows);

    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(simpleSchema, batches)),
      expectedRows,
    );
    assert.deepEqual(
      await readParquetRows(writeParquetToBufferSync(simpleSchema, batches)),
      expectedRows,
    );

    // SyncParquetScan -> writeParquet, writeParquetToBuffer, writeParquetToBufferSync
    for (const mode of ["writeParquet", "writeParquetToBuffer", "writeParquetToBufferSync"]) {
      const sf = openParquetSync(srcBuf);
      try {
        const scan = sf.scan({ batchSize: 2 });
        let outBuf;
        if (mode === "writeParquet") {
          const chunks = [];
          await writeParquet({ write(c) { chunks.push(c.slice()); } }, simpleSchema, scan);
          outBuf = concatChunks(chunks);
        } else if (mode === "writeParquetToBuffer") {
          outBuf = await writeParquetToBuffer(simpleSchema, scan);
        } else {
          outBuf = writeParquetToBufferSync(simpleSchema, scan);
        }

        assert.deepEqual(await readParquetRows(outBuf), expectedRows);
      } finally {
        sf.close();
      }
    }

    // AsyncIterable<ColumnBatch> (file.scan()) passes straight through
    const srcFile = await openParquet(SAMPLE_PATH);
    try {
      const reencoded = await writeParquetToBuffer(srcFile.schema, srcFile.scan({ batchSize: 15 }));
      assert.equal(readMetadataSync(reencoded).numRows, 40);
    } finally {
      await srcFile.close();
    }

    // Mixed sync and async iterables yielding both ColumnBatch and row objects preserve all rows.
    const mixedExpected = [...expectedRows.slice(0, 2), { id: 99n, label: "mixed" }];
    function* mixedSyncGen() {
      yield batches[0];
      yield { id: 99n, label: "mixed" };
    }

    async function* mixedAsyncGen() {
      yield batches[0];
      yield { id: 99n, label: "mixed" };
    }

    assert.deepEqual(
      await readParquetRows(writeParquetToBufferSync(simpleSchema, mixedSyncGen())),
      mixedExpected,
    );
    assert.deepEqual(
      await readParquetRows(await writeParquetToBuffer(simpleSchema, mixedAsyncGen())),
      mixedExpected,
    );
  });

  it("packs windowed ColumnView slices directly with unaligned bit offsets", async () => {
    const complexSchema = schema({
      id: p.int32(),
      flag: p.boolean().nullable(),
      label: p.utf8().nullable(),
      raw: p.binary().nullable(),
      fixed: p.fixedBinary(4),
      uid: p.uuid(),
      dec32: p.decimal32(9, 2),
      dec128: p.decimal128(18, 2),
      iv: p.interval("day-time"),
      vec: p.fixedList(p.float32(), 2),
      tags: p.list(p.utf8()),
      ltags: p.largeList(p.int32()),
      meta: p.struct({ k: p.utf8(), v: p.int32().nullable() }),
      attrs: p.map(p.utf8(), p.int32()),
      dict: p.dict("int32", p.utf8()).nullable(),
    });

    const rows = Array.from({ length: 12 }, (_, i) => {
      const iv = new Uint8Array(8);
      iv[0] = i;
      iv[4] = i + 1;
      const fixed = new Uint8Array([i, i + 1, i + 2, i + 3]);
      return {
        id: i,
        flag: i === 0 ? null : i % 2 === 0,
        label: i === 0 ? null : `row-${i}`,
        raw: i === 0 ? null : new Uint8Array([i, 255 - i]),
        fixed,
        uid: `00000000-0000-4000-8000-${String(i).padStart(12, "0")}`,
        dec32: `${i}.25`,
        dec128: `${i * 100}.50`,
        iv,
        vec: new Float32Array([i, i + 0.5]),
        tags: i % 3 === 0 ? [] : [`t${i}a`, `t${i}b`],
        ltags: [i, i * 10],
        meta: { k: `k${i}`, v: i % 2 === 0 ? i : null },
        attrs: new Map([[`a${i}`, i]]),
        dict: i === 0 ? null : i % 2 === 0 ? "alpha" : "beta",
      };
    });

    const buf = writeParquetToBufferSync(complexSchema, rows);
    const [batch] = await readParquet(buf, { requestedSchema: complexSchema });

    // Window [3, 10) has unaligned bit offset (3) and zero nulls in flag/label/raw/dict,
    // verifying all-valid sliced validity collapses cleanly even into a non-nullable schema.
    const nonNullTarget = schema({
      id: p.int32(),
      flag: p.boolean(),
      label: p.utf8(),
      raw: p.binary(),
      fixed: p.fixedBinary(4),
      uid: p.uuid(),
      dec32: p.decimal32(9, 2),
      dec128: p.decimal128(18, 2),
      iv: p.interval("day-time"),
      vec: p.fixedList(p.float32(), 2),
      tags: p.list(p.utf8()),
      ltags: p.largeList(p.int32()),
      meta: p.struct({ k: p.utf8(), v: p.int32().nullable() }),
      attrs: p.map(p.utf8(), p.int32()),
      dict: p.dict("int32", p.utf8()),
    });

    const viaSlice = writeParquetToBufferSync(nonNullTarget, batch.slice(3, 7));
    const readViaSlice = await readParquetRows(viaSlice, { requestedSchema: nonNullTarget });

    assert.equal(readViaSlice.length, 7);
    assert.deepEqual(readViaSlice.map((r) => r.id), [3, 4, 5, 6, 7, 8, 9]);
    assert.deepEqual(readViaSlice.map((r) => r.flag), [false, true, false, true, false, true, false]);
    assert.deepEqual(
      readViaSlice.map((r) => r.label),
      ["row-3", "row-4", "row-5", "row-6", "row-7", "row-8", "row-9"],
    );
    assert.deepEqual(
      readViaSlice.map((r) => Array.from(r.vec)),
      Array.from({ length: 7 }, (_, j) => [j + 3, j + 3.5]),
    );
    assert.deepEqual(readViaSlice[1].tags, ["t4a", "t4b"]);
    assert.deepEqual(readViaSlice[0].tags, []);
    assert.deepEqual(readViaSlice[2].ltags, [5, 50]);
    assert.deepEqual(readViaSlice[0].meta, { k: "k3", v: null });
    assert.deepEqual(readViaSlice[1].meta, { k: "k4", v: 4 });
    assert.equal(readViaSlice[0].attrs.get("a3"), 3);
    assert.equal(readViaSlice[0].dict, "beta");
    assert.equal(readViaSlice[1].dict, "alpha");

    for (const field of nonNullTarget.fields) {
      const view = batch.column(field.name);
      const win = packColumnView(view, field.type, 3, 7);
      assert.equal(win.length, 7);
      if (["flag", "label", "raw", "dict"].includes(field.name)) {
        assert.equal(win.validity, null);
      }
      assert.equal(packColumnView(view, field.type, 3).length, 9);
      assert.equal(packColumnView(view, field.type, 5, 0).length, 0);
      assert.throws(
        () => packColumnView(view, field.type, 10, 5),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Verify exact unaligned bit-shifting on both boolean values and surviving nulls.
    const flagWin = packColumnView(batch.column("flag"), p.boolean().type, 3, 7);
    assert.equal(flagWin.kind, "boolean");
    assert.equal(flagWin.validity, null);
    assert.equal(flagWin.values[0] & 0x7f, 0b0101010);

    const metaWin = packColumnView(batch.column("meta"), complexSchema.fields[12].type, 3, 7);
    assert.equal(metaWin.kind, "struct");
    assert.equal(metaWin.fields[1].validity[0] & 0x7f, 0b0101010);
  });

  it("packs unaligned nested list and map ColumnView slices end to end", async () => {
    const nestedUnalignedSchema = schema({
      lb: p.list(p.boolean().nullable()),
      lf16: p.list(p.float16().nullable()),
      liv: p.list(p.interval("day-time").nullable()),
      ldec: p.list(p.decimal128(18, 2).nullable()),
      lstr: p.list(p.largeUtf8().nullable()),
      lbin: p.list(p.largeBinary().nullable()),
      lstruct: p.list(p.struct({ x: p.int32(), y: p.utf8().nullable() })),
      lm: p.map(p.utf8(), p.int32().nullable()),
    });

    const mkIv = (a, b) => {
      const buf = new Uint8Array(8);
      buf[0] = a;
      buf[4] = b;
      return buf;
    };

    const nestedSrcRows = [
      {
        // Row 0 has 3 items so row 1 starts at unaligned bit offset 3.
        lb: [true, null, false],
        lf16: [1.5, null, -2.0],
        liv: [mkIv(1, 2), null, mkIv(3, 4)],
        ldec: ["1.00", null, "3.00"],
        lstr: ["p0", null, "p2"],
        lbin: [new Uint8Array([1]), null, new Uint8Array([3])],
        lstruct: [
          { x: 0, y: "a" },
          { x: 1, y: null },
          { x: 2, y: "c" },
        ],
        lm: new Map([
          ["k0", 0],
          ["k1", null],
          ["k2", 2],
        ]),
      },
      {
        lb: [false, true, null, true, false],
        lf16: [0.5, -0.5, null, 4.0, 8.0],
        liv: [mkIv(5, 6), null, mkIv(7, 8)],
        ldec: ["10.25", null, "-20.50"],
        lstr: ["s3", null, "s5"],
        lbin: [new Uint8Array([9, 8]), null, new Uint8Array([7])],
        lstruct: [
          { x: 10, y: null },
          { x: 11, y: "ok" },
        ],
        lm: new Map([
          ["m3", 30],
          ["m4", null],
          ["m5", 50],
        ]),
      },
      {
        lb: [true, false],
        lf16: [2.0],
        liv: [mkIv(9, 10)],
        ldec: ["99.99"],
        lstr: ["tail"],
        lbin: [new Uint8Array([42])],
        lstruct: [{ x: 99, y: "end" }],
        lm: new Map([["last", 99]]),
      },
    ];

    const nestedBuf = writeParquetToBufferSync(nestedUnalignedSchema, nestedSrcRows);
    const [nestedBatch] = await readParquet(nestedBuf, { requestedSchema: nestedUnalignedSchema });
    const nestedRewritten = writeParquetToBufferSync(nestedUnalignedSchema, nestedBatch.slice(1, 2));
    const nestedDecoded = await readParquetRows(nestedRewritten, {
      requestedSchema: nestedUnalignedSchema,
    });
    assert.deepEqual(nestedDecoded, nestedSrcRows.slice(1, 3));
  });

  it("chunks large ColumnView inputs across maxRowGroupRows boundaries", async () => {
    const bigSchema = schema({
      id: p.int32(),
      flag: p.boolean().nullable(),
      label: p.utf8().nullable(),
      vec: p.fixedList(p.float32(), 2),
      tags: p.list(p.utf8()),
    });

    const bigN = 20_000;
    const bigIds = new Int32Array(bigN);
    const bigVec = new Float32Array(bigN * 2);
    const bigFlags = new Array(bigN);
    const bigLabels = new Array(bigN);
    const bigTags = new Array(bigN);

    for (let i = 0; i < bigN; i += 1) {
      bigIds[i] = i;
      bigVec[i * 2] = i;
      bigVec[i * 2 + 1] = i + 0.25;
      bigFlags[i] = i % 11 === 0 ? null : i % 2 === 0;
      bigLabels[i] = i % 7 === 0 ? null : `v${i}`;
      bigTags[i] = i % 5 === 0 ? [] : [`x${i}`];
    }

    const bigSrc = writeParquetToBufferSync(bigSchema, {
      id: bigIds,
      flag: bigFlags,
      label: bigLabels,
      vec: bigVec,
      tags: bigTags,
    });

    const [bigBatch] = await readParquet(bigSrc, {
      requestedSchema: bigSchema,
      batchSize: bigN,
    });
    assert.equal(bigBatch.numRows, bigN);

    const bigOut = writeParquetToBufferSync(
      bigSchema,
      {
        id: bigBatch.column("id"),
        flag: bigBatch.column("flag"),
        label: bigBatch.column("label"),
        vec: bigBatch.column("vec"),
        tags: bigBatch.column("tags"),
      },
      { maxRowGroupRows: 16_384 },
    );

    const bigRead = await readParquetRows(bigOut, { requestedSchema: bigSchema });
    assert.equal(bigRead.length, bigN);
    assert.equal(bigRead[0].id, 0);
    assert.equal(bigRead[0].flag, null);
    assert.equal(bigRead[16_384].id, 16_384);
    assert.equal(bigRead[16_384].label, "v16384");
    assert.deepEqual(Array.from(bigRead[19_999].vec), [19_999, 19_999.25]);
    assert.deepEqual(bigRead[19_999].tags, ["x19999"]);
  });
});
