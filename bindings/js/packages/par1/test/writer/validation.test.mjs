import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import {
  ParquetError,
  createParquetWriter,
  openParquet,
  p,
  readParquet,
  readParquetRows,
  schema,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";
import { encodeFloat16, parseDecimalUnscaled } from "../../dist/engine/writer/pack/scalar.js";
import { packColumnView } from "../../dist/engine/writer/pack/view.js";
import { SAMPLE_PATH, concatChunks } from "../fixtures/paths.mjs";

describe("@par1/par1 writer validation & diagnostics", () => {
  it("validates float16 subnormals and exact scientific-notation decimal parsing", () => {
    assert.equal(encodeFloat16(0), 0x0000);
    assert.equal(encodeFloat16(-0), 0x8000);
    assert.equal(encodeFloat16(2 ** -25), 0x0000); // exact tie rounds to even (0)
    assert.equal(encodeFloat16(2 ** -25 * 1.5), 0x0001); // strictly > 2^-25 rounds up to min subnormal
    assert.equal(encodeFloat16(2 ** -24), 0x0001);
    assert.equal(encodeFloat16(65504), 0x7bff);
    assert.equal(encodeFloat16(65520), 0x7c00); // halfway to 65536 rounds up to +Inf

    assert.equal(parseDecimalUnscaled(1e21, 2), 100000000000000000000000n);
    assert.equal(parseDecimalUnscaled(1e-7, 7), 1n);
    assert.equal(parseDecimalUnscaled("1200", -2), 12n);
    assert.throws(
      () => parseDecimalUnscaled(1e-7, 2),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("validates required nulls, numeric bounds, float16 TypedArrays, nanosecond Date overflow, UUIDs, ColumnView types, and lengths", async () => {
    const s = schema({ id: p.int32(), name: p.utf8() });

    assert.throws(
      () => writeParquetToBufferSync(s, { id: [1, 2], name: ["ok", null] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ x: p.int32() }), { x: ["42"] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ x: p.int32() }), { x: [1.5] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ x: p.uint8() }), { x: [300] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ x: p.float32() }), { x: ["1.5"] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ x: p.float16() }), { x: new Int16Array([1]) }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () =>
        writeParquetToBufferSync(schema({ ts: p.timestamp("nanosecond", "UTC") }), {
          ts: [new Date("2500-01-01T00:00:00Z")],
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    for (const badUuid of [
      "10111213-1415-1617-1819-1a1b1c1d1e1z",
      "------------------------------------",
      "101112131415161718191a1b1c1d1e1f----",
    ]) {
      assert.throws(
        () => writeParquetToBufferSync(schema({ u: p.uuid() }), { u: [badUuid] }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Mismatched ColumnView logical types rejected
    const sampleBuf = writeParquetToBufferSync(
      schema({ a: p.int32(), b: p.utf8(), ts: p.timestamp("microsecond", "UTC") }),
      { a: [1], b: ["hi"], ts: [1000n] },
    );

    const f = await openParquet(sampleBuf);
    try {
      const batch = await f.scan().nextBatch();
      assert.throws(
        () => writeParquetToBufferSync(schema({ a: p.float32() }), { a: batch.column("a") }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      assert.throws(
        () => writeParquetToBufferSync(schema({ b: p.binary() }), { b: batch.column("b") }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      assert.throws(
        () =>
          writeParquetToBufferSync(schema({ ts: p.timestamp("millisecond", "UTC") }), {
            ts: batch.column("ts"),
          }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    } finally {
      await f.close();
    }

    // Mismatched column lengths rejected
    assert.throws(
      () => writeParquetToBufferSync(s, { id: [1, 2], name: ["only-one"] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("enforces decimal32, decimal64, decimal128, and decimal256 precision bounds with column paths", async () => {
    const dec128Schema = schema({ d: p.decimal128(5, 2) });
    const okBuf = writeParquetToBufferSync(dec128Schema, [
      { d: "999.99" },
      { d: "-999.99" },
      { d: 99999n },
      { d: -99999n },
    ]);
    assert.deepEqual(
      (await readParquetRows(okBuf, { requestedSchema: dec128Schema })).map((r) => r.d),
      ["999.99", "-999.99", "999.99", "-999.99"],
    );

    const leOverflow16 = new Uint8Array(16);
    new DataView(leOverflow16.buffer).setBigInt64(0, 9_999_999_999n, true);

    for (const bad of ["99999999.99", "1000.00", -1000, 100_000n, -100_000n, leOverflow16]) {
      assert.throws(
        () => writeParquetToBufferSync(dec128Schema, [{ d: bad }]),
        (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'd'/.test(err.message),
        `Expected decimal128(5,2) to reject ${String(bad)} with column path`,
      );
    }
    assert.throws(
      () => writeParquetToBufferSync(dec128Schema, { d: leOverflow16 }),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'd'/.test(err.message),
    );

    assert.throws(
      () => writeParquetToBufferSync(schema({ d: p.decimal32(4, 2) }), { d: new Int32Array([10_000]) }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () =>
        writeParquetToBufferSync(schema({ d: p.decimal64(5, 2) }), {
          d: new BigInt64Array([-100_000n]),
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const leOverflow32 = new Uint8Array(32);
    new DataView(leOverflow32.buffer).setBigInt64(0, 100_000n, true);
    assert.throws(
      () => writeParquetToBufferSync(schema({ d: p.decimal256(5, 2) }), { d: leOverflow32 }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const badDecimalView = {
      kind: "decimal",
      precision: 5,
      scale: 2,
      byteWidth: 16,
      length: 1,
      nullCount: 0,
      validity: null,
      data: leOverflow16,
      at: () => null,
      toArray: () => [],
    };
    assert.throws(
      () => writeParquetToBufferSync(dec128Schema, { d: badDecimalView }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("reports nested struct, list, and map decimal error paths matching default native Parquet paths", () => {
    const leOverflow16 = new Uint8Array(16);
    new DataView(leOverflow16.buffer).setBigInt64(0, 9_999_999_999n, true);

    const nestedDecSchema = schema({
      nested: p.struct({ price: p.decimal64(5, 2) }),
    });
    assert.throws(
      () => writeParquetToBufferSync(nestedDecSchema, [{ nested: { price: "1000.00" } }]),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 'nested\.price'/.test(err.message),
    );

    const listDecSchema = schema({
      items: p.list(p.decimal128(5, 2)),
    });
    for (const badVal of ["1000.00", leOverflow16]) {
      assert.throws(
        () => writeParquetToBufferSync(listDecSchema, [{ items: [badVal] }]),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          /Column 'items\.list\.item'/.test(err.message),
      );
    }

    const mapDecSchema = schema({
      prices: p.map(p.string(), p.decimal128(5, 2)),
    });
    for (const badVal of ["1000.00", leOverflow16]) {
      assert.throws(
        () => writeParquetToBufferSync(mapDecSchema, [{ prices: { a: badVal } }]),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          /Column 'prices\.entries\.value'/.test(err.message),
      );
    }

    // Nested list-of-struct decimal parse, scale, and overflow errors all report the full nested path.
    const listStructDecSchema = schema({
      items: p.list(p.struct({ price: p.decimal128(5, 2) })),
    });
    for (const badVal of ["1000.00", "1.001", "bad", "1e121", leOverflow16]) {
      assert.throws(
        () => writeParquetToBufferSync(listStructDecSchema, [{ items: [{ price: badVal }] }]),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          /Column 'items\.list\.item\.price'/.test(err.message),
        `Expected items.list.item.price path for ${String(badVal)}`,
      );
    }
  });

  it("reports column names on non-precision packing errors, strings, and writeBatch mismatches", async () => {
    const dec128Schema = schema({ d: p.decimal128(5, 2) });
    assert.throws(
      () => writeParquetToBufferSync(dec128Schema, [{ d: "not-a-decimal" }]),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'd'/.test(err.message),
    );
    assert.throws(
      () => writeParquetToBufferSync(dec128Schema, { d: ["1.001"] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'd'/.test(err.message),
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ u: p.uuid() }), [{ u: "not-a-uuid" }]),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'u'/.test(err.message),
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ tag: p.string() }), { tag: [123] }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 'tag'/.test(err.message) &&
        /at row 0/.test(err.message),
    );

    const srcBatchBuf = writeParquetToBufferSync(schema({ label: p.string() }), [{ label: "x" }]);
    const [srcBatch] = await readParquet(srcBatchBuf);
    assert.throws(
      () => writeParquetToBufferSync(schema({ label: p.int32() }), srcBatch),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'label'/.test(err.message),
    );
  });

  it("reports exact global row indices across chunked writeColumns and writeRows boundaries", () => {
    const bigColLen = 140_005;
    const badColIdx = 140_000;
    const bigInt8 = new Array(bigColLen).fill(1);
    bigInt8[badColIdx] = 999;
    assert.throws(
      () => writeParquetToBufferSync(schema({ b: p.int8() }), { b: bigInt8 }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 'b'/.test(err.message) &&
        new RegExp(`at row ${badColIdx}\\b`).test(err.message),
    );

    const bigStrs = new Array(bigColLen).fill("ok");
    bigStrs[badColIdx] = 42;
    assert.throws(
      () => writeParquetToBufferSync(schema({ s: p.string() }), { s: bigStrs }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 's'/.test(err.message) &&
        new RegExp(`at row ${badColIdx}\\b`).test(err.message),
    );

    const bigRowLen = 70_005;
    const badRowIdx = 70_000;
    function* badRowIter(kind) {
      for (let i = 0; i < bigRowLen; i += 1) {
        if (i === badRowIdx) {
          yield kind === "string" ? { v: 123 } : { v: 999 };
        } else {
          yield kind === "string" ? { v: "ok" } : { v: 1 };
        }
      }
    }

    assert.throws(
      () => writeParquetToBufferSync(schema({ v: p.int8() }), badRowIter("int8")),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 'v'/.test(err.message) &&
        new RegExp(`at row ${badRowIdx}\\b`).test(err.message),
    );
    assert.throws(
      () => writeParquetToBufferSync(schema({ v: p.string() }), badRowIter("string")),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /Column 'v'/.test(err.message) &&
        new RegExp(`at row ${badRowIdx}\\b`).test(err.message),
    );
  });

  it("rejects unbranded ColumnBatch wrappers and ColumnBatch passed to writeRows", async () => {
    const srcFile = await openParquet(SAMPLE_PATH);
    try {
      const realBatch = await srcFile.scan({ batchSize: 5 }).nextBatch();
      assert.ok(realBatch !== null);

      const manualWrapper = {
        numRows: realBatch.numRows,
        numColumns: realBatch.numColumns,
        schema: realBatch.schema,
        column: realBatch.column.bind(realBatch),
        columns: realBatch.columns.bind(realBatch),
        rows: realBatch.rows.bind(realBatch),
        toRows: realBatch.toRows.bind(realBatch),
        slice: realBatch.slice.bind(realBatch),
      };
      const spreadCopy = { ...realBatch };
      const protoWrapper = Object.create(realBatch);

      for (const fake of [manualWrapper, spreadCopy, protoWrapper]) {
        assert.throws(
          () => writeParquetToBufferSync(srcFile.schema, fake),
          (err) => err instanceof ParquetError && err.code === "invalid-input",
        );
        await assert.rejects(
          () => writeParquetToBuffer(srcFile.schema, fake),
          (err) => err instanceof ParquetError && err.code === "invalid-input",
        );

        async function* yieldFake() {
          yield fake;
        }
        await assert.rejects(
          () => writeParquetToBuffer(srcFile.schema, yieldFake()),
          (err) => err instanceof ParquetError && err.code === "invalid-input",
        );

        const wFake = await createParquetWriter({ write() {} }, srcFile.schema);
        await assert.rejects(
          () => wFake.writeBatch(fake),
          (err) => err instanceof ParquetError && err.code === "invalid-input",
        );
        await wFake.abort();
      }

      // Sync arrays of fake batches and passing batches to writeRows() must fail loudly.
      await assert.rejects(
        () => writeParquetToBuffer(srcFile.schema, [manualWrapper]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      assert.throws(
        () => writeParquetToBufferSync(srcFile.schema, [manualWrapper]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      const rowOnlyWriter = await createParquetWriter({ write() {} }, srcFile.schema);
      await assert.rejects(
        () => rowOnlyWriter.writeRows([realBatch]),
        (err) => err instanceof ParquetError && err.code === "invalid-input" && /writeBatch/.test(err.message),
      );
      await assert.rejects(
        () => rowOnlyWriter.writeRows([manualWrapper]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      await assert.rejects(
        () => rowOnlyWriter.writeRows(realBatch),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      await rowOnlyWriter.abort();
    } finally {
      await srcFile.close();
    }
  });

  it("rejects malformed ColumnView inputs, mutated offsets, invalid validity masks, and throwing getters", async () => {
    const complexSchema = schema({
      id: p.int32(),
      flag: p.boolean().nullable(),
      label: p.utf8().nullable(),
      uid: p.uuid(),
      attrs: p.map(p.utf8(), p.int32()),
    });
    const rows = Array.from({ length: 12 }, (_, i) => ({
      id: i,
      flag: i === 0 ? null : i % 2 === 0,
      label: i === 0 ? null : `row-${i}`,
      uid: `00000000-0000-4000-8000-${String(i).padStart(12, "0")}`,
      attrs: new Map([[`a${i}`, i]]),
    }));
    const buf = writeParquetToBufferSync(complexSchema, rows);
    const [batch] = await readParquet(buf, { requestedSchema: complexSchema });

    const goodBoolView = batch.column("flag");
    assert.throws(
      () =>
        packColumnView(
          { ...goodBoolView, length: 16, validity: new Uint8Array([0xff]) },
          p.boolean().nullable().type,
          3,
          8,
        ),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () =>
        packColumnView(
          { ...goodBoolView, length: 16, validity: null, values: new Uint8Array([0xff]) },
          p.boolean().type,
          3,
          8,
        ),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => packColumnView({ ...goodBoolView, validity: [true, false] }, p.boolean().nullable().type),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    for (const [badOff, badLen] of [
      [Number.NaN, 2],
      [0, Number.NaN],
      [1.5, 2],
      [0, 2.5],
      [-1, 2],
      [0, -1],
      [Number.POSITIVE_INFINITY, 1],
    ]) {
      assert.throws(
        () => packColumnView(batch.column("id"), p.int32().type, badOff, badLen),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    assert.throws(
      () =>
        writeParquetToBufferSync(schema({ id: p.int32() }), {
          id: { ...batch.column("id"), length: Number.POSITIVE_INFINITY },
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () =>
        packColumnView(
          { ...batch.column("attrs"), length: 2, offsets: new BigInt64Array([0n, 4294967297n, 2n]) },
          p.map(p.utf8(), p.int32()).type,
        ),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const mismatchListView = {
      kind: "list",
      length: 2,
      nullCount: 0,
      validity: null,
      offsets: new Int32Array([0, 1]),
      sizes: new BigInt64Array([1n, 1n]),
      values: batch.column("id"),
      at: () => null,
      toArray: () => [],
    };
    assert.throws(
      () =>
        packColumnView(mismatchListView, {
          kind: "list-view",
          item: p.int32().toField?.("item") ?? { name: "item", type: { kind: "int32" }, nullable: false },
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => packColumnView({ ...batch.column("uid"), byteWidth: 8 }, p.uuid().type),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => packColumnView({ ...batch.column("id"), kind: "bogus" }, p.int32().type),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Mutated ColumnView offsets passed to Writer fail with structured ParquetError.
    const labelCol = batch.column("label");
    assert.equal(labelCol.kind, "utf8");
    const savedMid = labelCol.offsets[1];
    labelCol.offsets[1] = 999_999;
    assert.throws(
      () => writeParquetToBufferSync(complexSchema, batch),
      (err) => err instanceof ParquetError && /offset/i.test(err.message),
    );
    labelCol.offsets[1] = savedMid;
    labelCol.offsets[labelCol.length] = 999_999;
    assert.throws(
      () => writeParquetToBufferSync(complexSchema, batch),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Explicit validity mask errors and null marked valid.
    assert.throws(
      () =>
        writeParquetToBufferSync(schema({ s: p.utf8().nullable() }), {
          s: { values: ["ok", null], validity: [true, true] },
        }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const n = 20_000;
    const scores = new Float64Array(n);
    for (const badValidity of [new Array(n + 100).fill(true), new Uint8Array(100), 123]) {
      assert.throws(
        () =>
          writeParquetToBufferSync(
            schema({ x: p.float64().nullable() }),
            { x: { values: scores, validity: badValidity } },
            { maxRowGroupRows: 16_384 },
          ),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Throwing getter inside string array must propagate cleanly without crashing N-API.
    const throwingArr = ["ok"];
    Object.defineProperty(throwingArr, 1, {
      enumerable: true,
      get() {
        throw new RangeError("getter boom");
      },
    });
    throwingArr.length = 2;
    assert.throws(
      () => writeParquetToBufferSync(schema({ s: p.utf8() }), { s: throwingArr }),
      (err) => /getter boom/.test(err.message),
    );
  });

  it("snapshots stateful schema getters once and rejects cyclic or malformed schemas", async () => {
    const makeGetterSchema = () => {
      let reads = 0;
      return {
        getReads: () => reads,
        schema: {
          get fields() {
            reads += 1;
            return [
              {
                name: reads === 1 ? "a" : "b",
                type: { kind: "int32" },
                nullable: false,
              },
            ];
          },
        },
      };
    };

    const gSync = makeGetterSchema();
    const gSyncBuf = writeParquetToBufferSync(gSync.schema, [{ a: 1, b: 2 }]);
    assert.equal(gSync.getReads(), 1);
    assert.deepEqual(await readParquetRows(gSyncBuf), [{ a: 1 }]);

    const gAsync = makeGetterSchema();
    const gAsyncBuf = await writeParquetToBuffer(gAsync.schema, [{ a: 1, b: 2 }]);
    assert.equal(gAsync.getReads(), 1);
    assert.deepEqual(await readParquetRows(gAsyncBuf), [{ a: 1 }]);

    const gStream = makeGetterSchema();
    const gStreamChunks = [];
    await writeParquet(
      { write(c) { gStreamChunks.push(c.slice()); } },
      gStream.schema,
      [{ a: 1, b: 2 }],
    );
    assert.equal(gStream.getReads(), 1);
    assert.deepEqual(await readParquetRows(concatChunks(gStreamChunks)), [{ a: 1 }]);

    const gFileDir = mkdtempSync(join(tmpdir(), "par1-getter-schema-"));
    try {
      const gFile = makeGetterSchema();
      const gOut = join(gFileDir, "getter.parquet");
      const gw = await createParquetWriter(gOut, gFile.schema);
      assert.equal(gFile.getReads(), 1);
      await gw.writeRows([{ a: 1, b: 2 }]);
      await gw.close();
      assert.deepEqual(await readParquetRows(gOut), [{ a: 1 }]);
    } finally {
      rmSync(gFileDir, { recursive: true, force: true });
    }

    // Overridden .map on fields array cannot bypass snapshotSchema single-read freeze.
    let evilReads = 0;
    const evilField = {
      get name() {
        evilReads += 1;
        return evilReads === 1 ? "a" : "b";
      },
      type: { kind: "int32" },
      nullable: false,
    };
    const evilFields = [evilField];
    evilFields.map = () => [evilField];
    const evilBuf = writeParquetToBufferSync({ fields: evilFields }, [{ a: 1, b: 2 }]);
    assert.equal(evilReads, 1);
    assert.deepEqual(await readParquetRows(evilBuf), [{ a: 1 }]);

    // Cyclic and malformed caller schemas fail cleanly with ParquetError("invalid-input").
    const cyclicType = { kind: "list" };
    cyclicType.item = { name: "item", type: cyclicType, nullable: false };
    assert.throws(
      () => writeParquetToBufferSync({ fields: [{ name: "c", type: cyclicType, nullable: false }] }, []),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const sparseFields = [];
    sparseFields[1] = { name: "ok", type: { kind: "int32" }, nullable: false };

    const arrField = [];
    arrField.name = "a";
    arrField.type = { kind: "int32" };
    arrField.nullable = false;

    function fnField() {}
    fnField.type = { kind: "int32" };
    fnField.nullable = false;

    for (const badSchema of [
      null,
      [],
      { fields: "not-an-array" },
      { fields: [null] },
      { fields: [undefined] },
      { fields: sparseFields },
      { fields: [arrField] },
      { fields: [fnField] },
      { fields: [{ name: "x", type: null, nullable: false }] },
      { fields: [{ name: "x", type: { kind: "bogus" }, nullable: false }] },
      { fields: [{ name: "x", type: { kind: "int32" }, nullable: false }], metadata: [] },
      {
        fields: [
          {
            name: "m",
            type: {
              kind: "map",
              key: { name: "key", type: { kind: "utf8" }, nullable: false },
              value: { name: "value", type: { kind: "int32" }, nullable: true },
              entriesMetadata: 123,
            },
            nullable: false,
          },
        ],
      },
      {
        fields: [
          {
            name: "m",
            type: {
              kind: "map",
              key: { name: "key", type: { kind: "utf8" }, nullable: false },
              value: { name: "value", type: { kind: "int32" }, nullable: true },
              entriesMetadata: null,
            },
            nullable: false,
          },
        ],
      },
    ]) {
      assert.throws(
        () => writeParquetToBufferSync(badSchema, []),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Reused FieldDef DAG freezes in O(N) without exponential re-traversal.
    let dagField = p.int32();
    for (let depth = 0; depth < 24; depth += 1) {
      dagField = p.struct({ l: dagField, r: dagField });
    }
    const dagSchema = schema({ root: dagField });
    assert.equal(Object.isFrozen(dagSchema.fields[0].type), true);
  });

  it("rejects unknown write option keys before touching output files", async () => {
    const s = schema({ id: p.int32() });

    assert.throws(
      () => writeParquetToBufferSync(s, [{ id: 1 }], { compressMode: "zstd" }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"compressMode"'),
    );
    assert.throws(
      () => writeParquetToBufferSync(s, [{ id: 1 }], { chunkBytes: 1024 }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"chunkBytes"'),
    );
    assert.throws(
      () => writeParquetToBufferSync(s, [{ id: 1 }], { signal: new AbortController().signal }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"signal"'),
    );
    await assert.rejects(
      () => writeParquetToBuffer(s, [{ id: 1 }], { chunkBytes: 1024 }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"chunkBytes"'),
    );
    assert.throws(
      () => writeParquetToBufferSync(s, [{ id: 1 }], { columns: { id: { compressMode: "zstd" } } }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"compressMode"'),
    );
    assert.throws(
      () => writeParquetToBufferSync(s, [{ id: 1 }], { bloomFilter: { fppRate: 0.01 } }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        err.message.includes('"fppRate"'),
    );

    // Rejecting an unknown option on createParquetWriter must leave existing files intact.
    const dir = mkdtempSync(join(tmpdir(), "par1-bad-write-opt-"));
    try {
      const target = join(dir, "existing.parquet");
      writeFileSync(target, "keep-me");
      await assert.rejects(
        () => createParquetWriter(target, s, { unknownOpt: true }),
        (err) =>
          err instanceof ParquetError &&
          err.code === "invalid-input" &&
          err.message.includes('"unknownOpt"'),
      );
      assert.equal(readFileSync(target, "utf8"), "keep-me");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("applies per-column write options for __proto__ and constructor columns", async () => {
    const protoSchema = schema({
      ["__proto__"]: p.int32(),
      constructor: p.int32(),
      other: p.int32(),
    });
    const row = {
      ["__proto__"]: 42,
      constructor: 7,
      other: 9,
    };
    const writeOpts = {
      compression: "uncompressed",
      columns: {
        ["__proto__"]: { compression: "zstd" },
        constructor: { compression: "zstd" },
      },
    };

    const syncBytes = writeParquetToBufferSync(protoSchema, [row], writeOpts);
    const asyncBytes = await writeParquetToBuffer(protoSchema, [row], writeOpts);

    for (const bytes of [syncBytes, asyncBytes]) {
      const meta = p.readMetadataSync(bytes);
      const rgCols = meta.rowGroups[0].columns;
      assert.equal(rgCols[0].compression, "zstd");
      assert.equal(rgCols[1].compression, "zstd");
      assert.equal(rgCols[2].compression, "uncompressed");

      const rows = await readParquetRows(bytes);
      assert.equal(rows.length, 1);
      assert.equal(Object.hasOwn(rows[0], "__proto__"), true);
      assert.equal(rows[0]["__proto__"], 42);
      assert.equal(rows[0].constructor, 7);
      assert.equal(rows[0].other, 9);
    }
  });
});
