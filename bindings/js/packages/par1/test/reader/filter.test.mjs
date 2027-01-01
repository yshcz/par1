import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  and,
  col,
  colFieldId,
  colLeaf,
  colPath,
  not,
  openParquet,
  or,
  p,
  readParquetRows,
  rowGroupIndex,
  rowNumber,
  schema,
} from "@par1/par1/reader";
import { writeParquetToBufferSync } from "@par1/par1/writer";
import { SAMPLE_PATH } from "../fixtures/paths.mjs";

describe("@par1/par1 reader filters & pruning", () => {
  it("supports expression builders, .orNull(), Date/BigInt/Uint8Array scalars, object shorthand, and pruning", async () => {
    const file = await openParquet(SAMPLE_PATH);
    try {
      // Single-RG point filter prunes row group 0 via stats/bloom.
      const prunedScan = file.scan({
        columns: ["id", "city"],
        filter: col("id").eq(35n),
        fetchPolicy: "filter-first",
        verifyChecksums: true,
      });
      const prunedRows = [];

      for await (const batch of prunedScan) {
        prunedRows.push(...batch.toRows({ int64: "number" }));
      }

      assert.equal(prunedRows.length, 1);
      assert.equal(prunedRows[0].id, 35);

      // fetchPolicy: "eager" works identically and legacy "row-group" is rejected.
      const eagerRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "city"],
        filter: col("id").eq(35n),
        fetchPolicy: "eager",
        int64: "number",
      });
      assert.deepEqual(eagerRows, prunedRows);
      await assert.rejects(
        () =>
          readParquetRows(SAMPLE_PATH, {
            columns: ["id"],
            fetchPolicy: /** @type {any} */ ("row-group"),
          }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      const metrics = prunedScan.metrics();
      assert.equal(metrics.rowGroupsPruned, 1);
      assert.equal(metrics.rowGroupsRead, 1);

      // Disabling rowGroupStats pruning changes pruning count
      const unprunedScan = file.scan({
        columns: ["id"],
        filter: col("id").eq(35),
        pruning: { rowGroupStats: false, bloomFilters: false, dictionaryPages: false, pageIndex: false },
      });
      for await (const _ of unprunedScan) {
        // drain
      }

      assert.equal(unprunedScan.metrics().rowGroupsPruned, 0);

      // .orNull(), between, isIn, notIn, endsWith, contains, notContains, like, notLike, Date, Uint8Array
      const orNullRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "city"],
        filter: col("city").eq("서울").orNull(),
        int64: "number",
      });
      assert.ok(orNullRows.some((r) => r.city === null));
      assert.ok(orNullRows.some((r) => r.city === "서울"));
      for (const r of orNullRows) {
        assert.ok(r.city === null || r.city === "서울");
      }

      const rangeRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "city", "created_at", "payload"],
        filter: and(
          col("id").between(2, 10),
          col("id").notIn([5, 6]),
          col("created_at").ge(new Date("2025-01-01T00:00:01Z")),
          or(
            col("city").endsWith("san"),
            col("city").like("Se%"),
            col("city").contains("울"),
          ),
        ),
        int64: "number",
      });
      assert.ok(rangeRows.length > 0);
      for (const r of rangeRows) {
        assert.ok(r.id >= 2 && r.id <= 10 && r.id !== 5 && r.id !== 6);
      }

      const payloadMatch = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "payload"],
        filter: col("payload").eq(new Uint8Array([1, 2, 255])),
        int64: "number",
      });
      assert.equal(payloadMatch.length, 1);
      assert.equal(payloadMatch[0].id, 2);

      // colPath and colLeaf selectors
      const leafRows = await readParquetRows(SAMPLE_PATH, {
        columns: [{ kind: "leaf", leaf: 0 }],
        filter: and(colLeaf(0).isIn([1, 2]), colPath(["request", "status"]).eq(200)),
        int64: "number",
      });
      assert.deepEqual(
        leafRows.map((r) => r.id),
        [2],
      );

      // colFieldId validation rejects missing fieldId cleanly
      await assert.rejects(
        async () => {
          const s = file.scan({ filter: colFieldId(9999).eq(1) });
          await s.nextBatch();
        },
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      // Complex AND + OR + NOT + nested struct path
      const expr = and(
        or(col("city").eq("서울"), col("request.city").startsWith("Bu")),
        not(col("score").lt(20)),
      );
      const complexRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "city", "score", "request"],
        filter: expr,
        int64: "number",
      });
      assert.ok(complexRows.length > 0);
      for (const r of complexRows) {
        assert.notEqual(r.score, null);
        assert.ok(r.score >= 20);
      }

      // Mongo-style object shorthand + $orNull + validation on malformed operators
      const objRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id", "score", "city"],
        filter: {
          id: { $gte: 10, $lte: 25 },
          $or: [{ city: { $eq: "Seoul", $orNull: true } }],
        },
        int64: "number",
      });
      assert.ok(objRows.length > 0);
      for (const r of objRows) {
        assert.ok(r.id >= 10 && r.id <= 25);
        assert.ok(r.city === "Seoul" || r.city === null);
      }

      assert.throws(
        () => file.scan({ filter: { city: { $orNull: true } } }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      assert.throws(
        () => file.scan({ filter: { city: { $isNull: "false" } } }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      // Virtual columns + rowNumber / rowGroupIndex filter
      const virtRows = await readParquetRows(SAMPLE_PATH, {
        columns: ["id"],
        virtualColumns: {
          _row: { kind: "rowNumber", offset: 100 },
          _rg: "rowGroupIndex",
        },
        filter: and(rowGroupIndex().eq(1), rowNumber().lt(23)),
        int64: "number",
      });
      assert.deepEqual(
        virtRows.map((r) => [r.id, r._row, r._rg]),
        [
          [21, 120, 1],
          [22, 121, 1],
          [23, 122, 1],
        ],
      );
    } finally {
      await file.close();
    }
  });

  it("binds filter scalar types via FilterSchema for duplicate field IDs and group nullability", async () => {
    const dt = p.float64().fieldId(7);
    const unselected = p.int64().fieldId(7);

    // Verify both physical column orderings with requestedSchema projecting only `dt`.
    for (const fullSchema of [
      schema({ unselected, dt }),
      schema({ dt, unselected }),
    ]) {
      const buf = writeParquetToBufferSync(fullSchema, [
        { unselected: 2n, dt: 1 },
        { unselected: 3n, dt: 1.5 },
      ]);

      const baseOpts = {
        requestedSchema: schema({ dt }),
        fieldMatching: "name",
      };

      assert.deepEqual(
        await readParquetRows(buf, { ...baseOpts, filter: col("dt").eq(1) }),
        [{ dt: 1 }],
      );
      assert.deepEqual(
        await readParquetRows(buf, { ...baseOpts, filter: colFieldId(7).eq(1) }),
        [{ dt: 1 }],
      );
      assert.deepEqual(
        await readParquetRows(buf, { ...baseOpts, filter: colFieldId(7).eq(1.5) }),
        [{ dt: 1.5 }],
      );
      assert.deepEqual(
        await readParquetRows(buf, { ...baseOpts, filter: not(colFieldId(7).eq(1)) }),
        [{ dt: 1.5 }],
      );
    }

    // Group-column IsNull/IsNotNull continues to work while value comparisons reject cleanly.
    const nestedSchema = schema({
      id: p.int32().fieldId(1),
      request: p.struct({ city: p.utf8().nullable().fieldId(101) }).nullable().fieldId(100),
    });

    const nestedBuf = writeParquetToBufferSync(nestedSchema, [
      { id: 1, request: { city: "Seoul" } },
      { id: 2, request: null },
    ]);

    for (const filter of [
      col("request").isNull(),
      colPath(["request"]).isNull(),
      colFieldId(100).isNull(),
    ]) {
      const rows = await readParquetRows(nestedBuf, { filter });
      assert.deepEqual(
        rows.map((r) => r.id),
        [2],
      );
    }

    await assert.rejects(
      () => readParquetRows(nestedBuf, { filter: col("request").eq(1) }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("filters UUID columns by hyphenated string, 32-hex string, and 16-byte Uint8Array", async () => {
    const uid1 = "550e8400-e29b-41d4-a716-446655440000";
    const uid2 = "6ba7b810-9dad-11d1-80b4-00c04fd430c8";
    const uid3 = "ffffffff-ffff-4fff-bfff-ffffffffffff";
    const s = schema({ id: p.int32(), uid: p.uuid() });
    const buf = writeParquetToBufferSync(s, [
      { id: 1, uid: uid1 },
      { id: 2, uid: uid2 },
      { id: 3, uid: uid3 },
    ]);

    const allWithUid = await readParquetRows(buf, { uuid: "string" });
    const matchedByStr = await readParquetRows(buf, { filter: { uid: allWithUid[1].uid } });
    assert.deepEqual(matchedByStr.map((r) => r.id), [2]);

    const matchedByHex32 = await readParquetRows(buf, {
      filter: col("uid").eq(uid1.replaceAll("-", "")),
    });
    assert.deepEqual(matchedByHex32.map((r) => r.id), [1]);

    const allWithUidBytes = await readParquetRows(buf, { uuid: "bytes" });
    const matchedByBytes = await readParquetRows(buf, {
      filter: col("uid").eq(allWithUidBytes[2].uid),
    });
    assert.deepEqual(matchedByBytes.map((r) => r.id), [3]);

    await assert.rejects(
      () => readParquetRows(buf, { filter: col("uid").eq("not-a-uuid") }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    await assert.rejects(
      () => readParquetRows(buf, { filter: col("uid").eq(new Uint8Array(8)) }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("filters decimal columns across numbers, scaled strings, bigints, raw bytes, sub-scale, and binary64 midpoints", async () => {
    const s = schema({
      id: p.int32(),
      price: p.decimal128(10, 2),
      signed: p.decimal64(8, 2),
    });
    const buf = writeParquetToBufferSync(s, [
      { id: 1, price: "1.00", signed: "-5.00" },
      { id: 2, price: "4.00", signed: "-4.00" },
      { id: 3, price: "9.00", signed: "-3.00" },
    ]);

    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: { $gt: 5 } } })).map((r) => r.id),
      [3],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: { $lt: "4.00" } } })).map((r) => r.id),
      [1],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: "4.00" } })).map((r) => r.id),
      [2],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: 4 } })).map((r) => r.id),
      [2],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: 400n } })).map((r) => r.id),
      [2],
    );

    const rawDecRows = await readParquetRows(buf, { decimal: "raw" });
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: rawDecRows[1].price } })).map((r) => r.id),
      [2],
    );

    // Sub-scale decimal comparisons (4.005 on scale=2 lies strictly between 4.00 and 4.01).
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: { $gt: "4.005" } } })).map((r) => r.id),
      [3],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: { $lt: "4.005" } } })).map((r) => r.id),
      [1, 2],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { price: "4.005" } })).map((r) => r.id),
      [],
    );
    // Negative sub-scale decimal comparisons (-4.005 lies strictly between -4.01 and -4.00).
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { signed: { $gt: "-4.005" } } })).map((r) => r.id),
      [2, 3],
    );
    assert.deepEqual(
      (await readParquetRows(buf, { filter: { signed: { $lt: "-4.005" } } })).map((r) => r.id),
      [1],
    );

    // JS number decimal filter uses ECMAScript Number::toString() so binary64
    // midpoints like 1000000000000000.2 match the exact row written by the JS writer.
    const midpointSchema = schema({ d: p.decimal64(18, 1) });
    const midpointNum = 1000000000000000.2;

    const midpointBuf = writeParquetToBufferSync(midpointSchema, [
      { d: midpointNum },
      { d: "1000000000000000.3" },
    ]);
    assert.deepEqual(
      await readParquetRows(midpointBuf, { filter: { d: midpointNum } }),
      [{ d: "1000000000000000.2" }],
    );
    assert.deepEqual(
      await readParquetRows(midpointBuf, { filter: { d: "1000000000000000.2" } }),
      [{ d: "1000000000000000.2" }],
    );
  });

  it("filters date32 day counts and timestamp Unix ms numbers across all units", async () => {
    const date32Schema = schema({ id: p.int32(), day: p.date32() });
    const date32Buf = writeParquetToBufferSync(date32Schema, [
      { id: 1, day: new Date("1970-01-02T00:00:00Z") },
      { id: 2, day: new Date("2026-01-01T00:00:00Z") },
    ]);

    const date32NumRows = await readParquetRows(date32Buf, {
      requestedSchema: date32Schema,
      timestamps: "number",
    });
    assert.deepEqual(date32NumRows, [
      { id: 1, day: 1 },
      { id: 2, day: 20454 },
    ]);
    assert.deepEqual(
      (await readParquetRows(date32Buf, { filter: { day: date32NumRows[1].day } })).map(
        (r) => r.id,
      ),
      [2],
    );
    assert.deepEqual(
      (await readParquetRows(date32Buf, { filter: { day: date32NumRows[0].day } })).map(
        (r) => r.id,
      ),
      [1],
    );

    const ts2026a = Date.UTC(2026, 0, 1, 0, 0, 0);
    const ts2026b = Date.UTC(2026, 5, 15, 12, 30, 0);
    const ts2026c = Date.UTC(2026, 11, 31, 23, 59, 59);
    const tsSchema = schema({
      id: p.int32(),
      ts_us: p.timestamp("microsecond", "UTC"),
      ts_ns: p.timestamp("nanosecond", "UTC"),
      ts_ms: p.timestamp("millisecond", null),
    });
    const tsBuf = writeParquetToBufferSync(tsSchema, [
      { id: 1, ts_us: ts2026a, ts_ns: ts2026a, ts_ms: ts2026a },
      { id: 2, ts_us: ts2026b, ts_ns: ts2026b, ts_ms: ts2026b },
      { id: 3, ts_us: ts2026c, ts_ns: ts2026c, ts_ms: ts2026c },
    ]);

    // Timestamp numeric filter uses Unix ms across all units (matching timestamps: "number"),
    // while bigint continues to compare in raw column units.
    const numTsRows = await readParquetRows(tsBuf, { timestamps: "number" });
    assert.equal(numTsRows[1].ts_us, ts2026b);
    assert.deepEqual(
      (await readParquetRows(tsBuf, { filter: { ts_us: numTsRows[1].ts_us } })).map((r) => r.id),
      [2],
    );
    assert.deepEqual(
      (await readParquetRows(tsBuf, { filter: { ts_ns: { $gte: ts2026b } } })).map((r) => r.id),
      [2, 3],
    );
    assert.deepEqual(
      (await readParquetRows(tsBuf, { filter: { ts_ms: ts2026a } })).map((r) => r.id),
      [1],
    );
    assert.deepEqual(
      (await readParquetRows(tsBuf, { filter: { ts_us: BigInt(ts2026b) * 1000n } })).map((r) => r.id),
      [2],
    );
  });

  it("rejects explicit undefined values and forged FilterExpr objects instead of widening queries", async () => {
    const buf = writeParquetToBufferSync(schema({ id: p.int32() }), [{ id: 1 }, { id: 2 }]);

    for (const badFilter of [
      { id: undefined },
      { id: { $eq: undefined } },
      { id: { $eq: undefined, $gte: 1 } },
      { id: { $orNull: undefined, $eq: 1 } },
      { $and: undefined },
      { $or: undefined },
      { $not: undefined },
      { __par1Filter: true, op: "cond" },
    ]) {
      await assert.rejects(
        () => readParquetRows(buf, { filter: badFilter }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `Expected invalid-input for filter ${JSON.stringify(badFilter)}`,
      );
    }
  });

  it("enforces the AST node budget during N-API parsing before column binding", async () => {
    const buf = writeParquetToBufferSync(schema({ id: p.int32() }), [{ id: 1 }, { id: 2 }]);

    // Shared-reference JS DAG of 2^16 - 1 = 65,535 nodes plus a trailing invalid column
    // totals 65,537 nodes; N-API must fail on the node budget before binding `missing`.
    let dag = col("id").isNull();
    for (let i = 0; i < 15; i += 1) {
      dag = or(dag, dag);
    }
    await assert.rejects(
      () => readParquetRows(buf, { filter: or(dag, col("missing").eq(1)) }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );

    // Deeper shared DAG (2^21 - 1 nodes) and wide flat conjunction (65,537 nodes) both fail fast.
    let deepDag = col("id").isNull();
    for (let i = 0; i < 20; i += 1) {
      deepDag = or(deepDag, deepDag);
    }
    await assert.rejects(
      () => readParquetRows(buf, { filter: deepDag }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );

    const wide = and(...Array.from({ length: 65_536 }, () => col("id").isNull()));
    await assert.rejects(
      () => readParquetRows(buf, { filter: wide }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );

    // Nested wide arrays pre-reserve all siblings upfront: 1 + 32,768 + 32,768 = 65,537
    // must reject before allocating the inner array or binding its first child (`missing`).
    const leaf = col("id").isNull();
    const inner = or(col("missing").eq(1), ...Array.from({ length: 32_767 }, () => leaf));
    const nestedWide = or(inner, ...Array.from({ length: 32_767 }, () => leaf));
    await assert.rejects(
      () => readParquetRows(buf, { filter: nestedWide }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );
  });

  it("enforces depth and node budgets during JS plain-object filter normalization", async () => {
    const buf = writeParquetToBufferSync(schema({ id: p.int32() }), [{ id: 1 }, { id: 2 }]);

    // Shared plain-object DAG (2^17 - 1 = 131,071 nodes) must stop before visiting all 65,536 leaves.
    let dagLeafVisits = 0;
    const countedLeaf = {
      get id() {
        dagLeafVisits += 1;
        return null;
      },
    };
    let objDag = countedLeaf;
    for (let i = 0; i < 16; i += 1) {
      objDag = { $or: [objDag, objDag] };
    }
    await assert.rejects(
      () => readParquetRows(buf, { filter: objDag }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );
    assert.ok(dagLeafVisits < 32_768, `expected early cutoff, got ${dagLeafVisits} leaf visits`);

    // Nested wide plain-object arrays (1 + 32,768 + 32,768 = 65,537) reject with zero leaf visits.
    let nestedLeafVisits = 0;
    const tracked = {
      get id() {
        nestedLeafVisits += 1;
        return null;
      },
    };
    const innerObj = { $or: [tracked, ...Array.from({ length: 32_767 }, () => tracked)] };
    const outerObj = { $or: [innerObj, ...Array.from({ length: 32_767 }, () => tracked)] };
    await assert.rejects(
      () => readParquetRows(buf, { filter: outerObj }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );
    assert.equal(nestedLeafVisits, 0);

    // Exact node budget boundary (65,536 allowed, 65,537 rejected).
    const atLimit = { $or: Array.from({ length: 65_535 }, () => ({ id: 1 })) };
    assert.deepEqual(await readParquetRows(buf, { filter: atLimit }), [{ id: 1 }]);

    const overLimit = { $or: Array.from({ length: 65_536 }, () => ({ id: 1 })) };
    await assert.rejects(
      () => readParquetRows(buf, { filter: overLimit }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /node count exceeds maximum of 65536/.test(err.message),
    );

    // Exact depth boundary (255 nested $not allowed -> leaf at depth 255; 256 rejected).
    let depth255 = { id: 1 };
    for (let i = 0; i < 255; i += 1) {
      depth255 = { $not: depth255 };
    }
    assert.deepEqual(await readParquetRows(buf, { filter: depth255 }), [{ id: 2 }]);

    const depth256 = { $not: depth255 };
    await assert.rejects(
      () => readParquetRows(buf, { filter: depth256 }),
      (err) =>
        err instanceof ParquetError &&
        err.code === "invalid-input" &&
        /nesting depth exceeds maximum of 256/.test(err.message),
    );
  });
});
