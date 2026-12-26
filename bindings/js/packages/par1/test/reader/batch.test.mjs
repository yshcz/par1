import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  openParquet,
  p,
  readParquet,
  readParquetRows,
  schema,
} from "@par1/par1/reader";
import { writeParquetToBufferSync } from "@par1/par1/writer";
import { SAMPLE_BYTES, SAMPLE_PATH } from "../fixtures/paths.mjs";

describe("@par1/par1 reader batch & materialization", () => {
  it("reads all scalar, temporal, decimal, UUID, float16, embedding, and nested types", async () => {
    const batches = await readParquet(SAMPLE_PATH);
    assert.ok(batches.length >= 1);

    const rows = await readParquetRows(SAMPLE_PATH, {
      int64: "number",
      timestamps: "date",
      decimal: "string",
      float16: "number",
      uuid: "string",
    });
    assert.equal(rows.length, 40);

    // Row 0 has nulls on every nullable column; id=1 is non-null.
    assert.equal(rows[0].id, 1);
    assert.equal(rows[0].score, null);
    assert.equal(rows[0].active, null);
    assert.equal(rows[0].city, null);
    assert.equal(rows[0].payload, null);
    assert.equal(rows[0].price, null);
    assert.equal(rows[0].created_at, null);
    assert.equal(rows[0].uid, null);
    assert.equal(rows[0].half, null);
    assert.equal(rows[0].embedding, null);
    assert.equal(rows[0].tags, null);
    assert.equal(rows[0].request, null);
    assert.equal(rows[0].attrs, null);

    assert.equal(rows[1].id, 2);
    assert.equal(rows[1].score, 12.5);
    assert.equal(rows[1].active, false);
    assert.equal(rows[1].city, "Busan");
    assert.deepEqual(Array.from(rows[1].payload), [1, 2, 255]);
    assert.equal(rows[1].price, "1.75");
    assert.ok(rows[1].created_at instanceof Date);
    assert.equal(rows[1].created_at.toISOString(), "2025-01-01T00:00:01.000Z");
    assert.equal(rows[1].uid, "10111213-1415-1617-1819-1a1b1c1d1e1f");
    assert.equal(rows[1].half, -2.0);
    assert.deepEqual(Array.from(rows[1].embedding), [1, 1.25, 1.5, 1.75]);
    assert.deepEqual(rows[1].tags, ["canary"]);
    assert.deepEqual(rows[1].request, { city: null, status: 200 });
    assert.ok(rows[1].attrs instanceof Map);
    assert.equal(rows[1].attrs.get("k1"), 1);
    assert.equal(rows[1].attrs.get("k2"), 10);

    // Row 3: negative decimal (-380 => "-3.80"), UTF-8 Korean city ("서울")
    assert.equal(rows[3].city, "서울");
    assert.equal(rows[3].price, "-3.80");
    assert.deepEqual(rows[3].tags, ["canary", "v2"]);
    assert.deepEqual(rows[3].request, { city: "부산", status: 500 });

    // Alternative materialization policies
    const rawRows = await readParquetRows(SAMPLE_BYTES, {
      columns: ["id", "price", "created_at", "uid", "half"],
      limit: 2,
      int64: "string",
      timestamps: "number",
      decimal: "bigint",
      float16: "uint16",
      uuid: "bytes",
    });

    assert.equal(rawRows[1].id, "2");
    assert.equal(rawRows[1].price, 175n);
    assert.equal(rawRows[1].created_at, 1_735_689_601_000);
    assert.ok(rawRows[1].uid instanceof Uint8Array);
    assert.equal(rawRows[1].uid.byteLength, 16);
    assert.equal(rawRows[1].half, 0xc000);

    const rawDecRows = await readParquetRows(SAMPLE_BYTES, {
      columns: ["price"],
      limit: 2,
      decimal: "raw",
    });

    assert.ok(rawDecRows[1].price instanceof Uint8Array);
    assert.equal(rawDecRows[1].price.byteLength, 16);
  });

  it("slices every column kind accurately, propagates parent struct nulls, and rejects NaN indices", async () => {
    const [batch] = await readParquet(SAMPLE_PATH, { batchSize: 40 });
    assert.equal(batch.numRows, 20);

    // batch.columns() uses null prototype
    const colMap = batch.columns();
    assert.equal(Object.getPrototypeOf(colMap), null);
    assert.equal(colMap["id"].length, 20);

    // Dotted lookup into nullable struct propagates parent null on row 0
    const statusCol = batch.column("request.status");
    assert.equal(statusCol.at(0), null);
    assert.equal(statusCol.at(1), 200);
    assert.equal(statusCol.at(4), null);
    assert.equal(statusCol.at(3), 500);

    // Out-of-bounds and NaN / fractional .at() return undefined
    const idCol = batch.column("id");
    assert.equal(idCol.at(-1), undefined);
    assert.equal(idCol.at(20), undefined);
    assert.equal(idCol.at(Number.NaN), undefined);
    assert.equal(idCol.at(1.5), undefined);
    assert.throws(
      () => batch.slice(Number.NaN, 5),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Unaligned slice (offset = 3, length = 11) across all column kinds
    const offset = 3;
    const length = 11;
    const sliced = batch.slice(offset, length);
    assert.equal(sliced.numRows, length);

    // Parent struct null masking on sliced dotted lookup: row 4 is index 1 in slice.
    assert.equal(sliced.column("request.status").at(0), 500);
    assert.equal(sliced.column("request.status").at(1), null);

    // Boolean bit-shifted values buffer agrees with .at() and original batch.
    const slicedBool = sliced.column("active");
    const origBool = batch.column("active");
    assert.equal(slicedBool.kind, "boolean");
    for (let i = 0; i < length; i += 1) {
      assert.equal(slicedBool.at(i), origBool.at(offset + i));
      if (slicedBool.at(i) !== null) {
        const bit = ((slicedBool.values[i >>> 3] >>> (i & 7)) & 1) !== 0;
        assert.equal(bit, slicedBool.at(i));
      }
    }

    // UUID / FixedSizeBinary byte-sliced .data agrees with .at()
    const slicedUid = sliced.column("uid");
    assert.equal(slicedUid.kind, "uuid");
    assert.equal(slicedUid.data.byteLength, length * 16);
    assert.equal(slicedUid.at(0), batch.column("uid").at(offset));

    // Decimal sliced .data agrees with .at() and toArray()
    const slicedPrice = sliced.column("price");
    assert.equal(slicedPrice.kind, "decimal");
    assert.equal(slicedPrice.data.byteLength, length * 16);
    assert.equal(slicedPrice.at(0), "-3.80");
    assert.deepEqual(slicedPrice.toArray(), batch.column("price").toArray().slice(offset, offset + length));

    // Struct uses null prototype after slicing
    const slicedReq = sliced.column("request");
    assert.equal(slicedReq.kind, "struct");
    assert.equal(Object.getPrototypeOf(slicedReq.fields), null);
    assert.deepEqual(slicedReq.at(0), { city: "부산", status: 500 });
    assert.equal(slicedReq.at(1), null);

    // List, Map, FixedSizeList, Utf8, Binary, Primitive all match unsliced reference
    for (const colName of ["id", "score", "city", "payload", "embedding", "tags", "attrs"]) {
      const sCol = sliced.column(colName);
      const oCol = batch.column(colName);
      assert.deepEqual(
        sCol.toArray({ int64: "number" }),
        oCol.toArray({ int64: "number" }).slice(offset, offset + length),
      );
    }

    // Slice containing zero nulls normalizes validity to null.
    const noNullSlice = batch.slice(1, 3);
    assert.equal(noNullSlice.column("score").nullCount, 0);
    assert.equal(noNullSlice.column("score").validity, null);

    // Sliced toRows() and rows() agree exactly with unsliced window.
    assert.equal("toObjects" in batch, false);
    const fullObjs = batch.toRows({ int64: "number" });
    assert.deepEqual(sliced.toRows({ int64: "number" }), fullObjs.slice(offset, offset + length));
    assert.deepEqual(
      Array.from(sliced.rows({ int64: "number" })),
      fullObjs.slice(offset, offset + length),
    );
  });

  it("supports row selections, empty column projection, deletion vectors, and ReadableStream cancel", async () => {
    const file = await openParquet(SAMPLE_PATH);
    try {
      const rgsInRange = file.rowGroupsInByteRange(0, SAMPLE_BYTES.byteLength);
      assert.deepEqual(rgsInRange, [0, 1]);

      // Empty column projection yields batches with 0 columns and 40 total rows.
      const countBatches = await readParquet(SAMPLE_PATH, { columns: [] });
      assert.equal(countBatches.reduce((acc, b) => acc + b.numRows, 0), 40);
      assert.equal(countBatches[0].numColumns, 0);

      // rows.indices, rows.ranges, rows.excludeRanges, and out-of-bounds validation
      const byIdx = await readParquetRows(SAMPLE_PATH, {
        columns: ["id"],
        rows: { rowGroups: [0, 1], indices: [25, 0, 2] },
        int64: "number",
      });
      assert.deepEqual(
        byIdx.map((r) => r.id),
        [1, 3, 26],
      );

      assert.throws(
        () => file.scan({ rows: { rowGroups: [0], indices: [999] } }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      const byRanges = await readParquetRows(SAMPLE_PATH, {
        columns: ["id"],
        rows: { ranges: [[1, 3], [20, 22]] },
        int64: "number",
      });
      assert.deepEqual(
        byRanges.map((r) => r.id),
        [2, 3, 21, 22],
      );

      // Exclude rows 0, 1, 20, 21 using BigUint64Array combined with rowGroups
      const deleted = new BigUint64Array([0n, 1n, 20n, 21n]);
      const kept = await readParquetRows(SAMPLE_PATH, {
        columns: ["id"],
        rows: { rowGroups: [0, 1], excludeIndices: deleted },
        offset: 1,
        limit: 5,
        int64: "number",
      });
      assert.deepEqual(
        kept.map((r) => r.id),
        [4, 5, 6, 7, 8],
      );

      // ReadableStream full read + early cancel()
      const scan = file.scan({ columns: ["id", "city"], batchSize: 10 });
      const reader = scan.toReadableStream().getReader();
      const first = await reader.read();
      assert.equal(first.done, false);
      assert.equal(first.value.numRows, 10);
      await reader.cancel();
      assert.equal(await scan.nextBatch(), null);
    } finally {
      await file.close();
      // Idempotent close
      await file.close();
    }
  });

  it("preserves __proto__ top-level and nested struct columns as own properties and supports reader-subpath schema()", async () => {
    const protoSchema = {
      fields: [
        { name: "__proto__", type: { kind: "int32" }, nullable: false },
        {
          name: "meta",
          nullable: false,
          type: {
            kind: "struct",
            fields: [
              { name: "__proto__", type: { kind: "utf8" }, nullable: false },
              { name: "ok", type: { kind: "int32" }, nullable: false },
            ],
          },
        },
      ],
    };

    const metaRow = { ok: 7 };
    Object.defineProperty(metaRow, "__proto__", {
      value: "inner-proto",
      enumerable: true,
      writable: true,
      configurable: true,
    });

    const cols = Object.create(null);
    cols["__proto__"] = new Int32Array([42, 99]);
    cols["meta"] = [metaRow, metaRow];

    const buf = writeParquetToBufferSync(protoSchema, cols);
    const [batch] = await readParquet(buf);
    assert.equal(batch.column(0).at(0), 42);
    assert.equal(batch.column("__proto__").at(1), 99);

    for (const materialized of [batch.toRows(), Array.from(batch.rows())]) {
      assert.equal(materialized.length, 2);
      assert.equal(Object.getPrototypeOf(materialized[0]), Object.prototype);
      assert.equal(Object.hasOwn(materialized[0], "__proto__"), true);
      assert.equal(materialized[0]["__proto__"], 42);
      assert.equal(materialized[1]["__proto__"], 99);
      assert.equal(Object.getPrototypeOf(materialized[0].meta), Object.prototype);
      assert.equal(Object.hasOwn(materialized[0].meta, "__proto__"), true);
      assert.equal(materialized[0].meta["__proto__"], "inner-proto");
      assert.equal(materialized[0].meta.ok, 7);
    }

    // schema() and p.*() imported directly from @par1/par1/reader work as requestedSchema.
    const req = schema({ id: p.int64(), city: p.string().nullable() });
    const reqRows = await readParquetRows(SAMPLE_PATH, {
      requestedSchema: req,
      limit: 2,
      int64: "number",
    });
    assert.deepEqual(reqRows, [
      { id: 1, city: null },
      { id: 2, city: "Busan" },
    ]);
  });
});
