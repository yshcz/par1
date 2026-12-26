import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  isWriterAvailable,
  p,
  readMetadataSync,
  readParquetRows,
  schema,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";
import {
  compiledFeatures as writerCompiledFeatures,
  isWriterAvailable as writerSubpathAvailable,
  version as writerVersion,
} from "@par1/par1/writer";

describe("@par1/par1 writer roundtrip & codecs", () => {
  it("exposes subpath availability helpers and metadata", () => {
    assert.equal(isWriterAvailable(), true);
    assert.equal(writerSubpathAvailable(), true);
    assert.equal(writerCompiledFeatures().writer, true);
    assert.equal(typeof writerVersion(), "string");
    assert.ok(writerVersion().length > 0);
  });

  it("writes all compression codecs and verifies wire codec metadata and decoded roundtrip", async () => {
    const s = schema({
      id: p.int64(),
      label: p.utf8().nullable(),
    });
    const cols = {
      id: new BigInt64Array([1n, 2n, 3n, 4n]),
      label: ["alpha", null, "서울", "gamma"],
    };

    const cases = [
      { compression: "uncompressed", expected: "uncompressed" },
      { compression: "snappy", expected: "snappy" },
      { compression: "gzip", compressionLevel: 6, expected: "gzip" },
      { compression: "brotli", compressionLevel: 4, expected: "brotli" },
      { compression: "lz4", expected: "lz4-raw" },
      { compression: "lz4-hadoop", expected: "lz4-hadoop" },
      { compression: "zstd", compressionLevel: 3, expected: "zstd" },
    ];

    for (const c of cases) {
      const bytes = writeParquetToBufferSync(s, cols, {
        compression: c.compression,
        compressionLevel: c.compressionLevel,
      });

      const meta = readMetadataSync(bytes);
      assert.equal(meta.numRows, 4);
      assert.equal(meta.rowGroups[0].columns[0].compression, c.expected);

      const decoded = await readParquetRows(bytes, { int64: "bigint" });
      assert.deepEqual(decoded, [
        { id: 1n, label: "alpha" },
        { id: 2n, label: null },
        { id: 3n, label: "서울" },
        { id: 4n, label: "gamma" },
      ]);
    }
  });

  it("round-trips all scalar, temporal, decimal, UUID, float16, embedding, dict, and nested types", async () => {
    const fullSchema = schema(
      {
        id: p.int64().fieldId(1),
        u64: p.uint64(),
        i8: p.int8().nullable(),
        i16: p.int16().nullable(),
        u8: p.uint8().nullable(),
        u16: p.uint16().nullable(),
        u32: p.uint32().nullable(),
        f32: p.float32().nullable(),
        f64: p.float64().nullable(),
        f16: p.float16().nullable(),
        flag: p.boolean().nullable(),
        empty: p.nullType(),

        text: p.utf8().nullable(),
        big_text: p.largeUtf8().nullable(),
        dict_text: p.dict("int32", p.utf8().nullable()),
        bin: p.binary().nullable(),
        big_bin: p.largeBinary().nullable(),
        fixed4: p.fixedBinary(4).nullable(),
        uid: p.uuid().nullable(),

        d32: p.date32().nullable(),
        d64: p.date64().nullable(),
        t32: p.time32("millisecond").nullable(),
        t64: p.time64("microsecond").nullable(),
        dur: p.duration("microsecond").nullable(),
        iv: p.interval("month-day-nano").nullable(),
        ts: p.timestamp("microsecond", "UTC").nullable(),
        ts_naive: p.timestamp("millisecond", null).nullable(),

        dec32: p.decimal32(9, 2).nullable(),
        dec64: p.decimal64(18, 3).nullable(),
        dec128: p.decimal128(18, 2).nullable(),
        dec256: p.decimal256(50, 4).nullable(),

        vec: p.fixedList(p.float32(), 4).nullable(),
        tags: p.list(p.utf8().nullable()).nullable(),
        big_tags: p.largeList(p.int32().nullable()).nullable(),
        nested: p
          .struct({
            code: p.int32(),
            note: p.utf8().nullable(),
          })
          .nullable(),
        attrs: p.map(p.utf8(), p.int32().nullable()).nullable(),
      },
      { author: "par1-test" },
    );

    // TypedSchema must not attach extra runtime properties beyond fields/metadata.
    assert.deepEqual(Object.keys(fullSchema).sort(), ["fields", "metadata"]);

    const ivBytes = new Uint8Array(16);
    const ivView = new DataView(ivBytes.buffer);
    ivView.setInt32(0, 1, true); // months
    ivView.setInt32(4, 2, true); // days
    ivView.setBigInt64(8, 3_000_000n, true); // 3ms in nanoseconds (Parquet INTERVAL is ms-aligned)

    const rows = [
      {
        id: 1n,
        u64: 10n,
        i8: -128,
        i16: -32768,
        u8: 255,
        u16: 65535,
        u32: 4294967295,
        f32: 1.5,
        f64: 3.141592653589793,
        f16: -2.0,
        flag: true,
        empty: null,

        text: "hello",
        big_text: "large-hello",
        dict_text: "cat-a",
        bin: new Uint8Array([1, 2, 3]),
        big_bin: new Uint8Array([9, 8, 7]),
        fixed4: new Uint8Array([10, 20, 30, 40]),
        uid: "10111213-1415-1617-1819-1a1b1c1d1e1f",

        d32: new Date("2025-01-02T00:00:00Z"),
        d64: new Date("2025-01-02T12:34:56.789Z"),
        t32: 3_600_000,
        t64: 3_600_000_000n,
        dur: 500_000n,
        iv: ivBytes,
        ts: new Date("2025-01-01T00:00:01.000Z"),
        ts_naive: new Date("2025-06-15T08:00:00.000Z"),

        dec32: "123.45",
        dec64: "9999999999.125",
        dec128: "-9876543210.25",
        dec256: "1234567890123456789012345678901234567890.1234",

        vec: new Float32Array([1, 2, 3, 4]),
        tags: ["a", null, "서울"],
        big_tags: [10, null, 30],
        nested: { code: 200, note: "ok" },
        attrs: new Map([
          ["x", 1],
          ["y", null],
        ]),
      },
      {
        id: 2n,
        u64: 18446744073709551615n,
        i8: null,
        i16: null,
        u8: null,
        u16: null,
        u32: null,
        f32: null,
        f64: null,
        f16: null,
        flag: null,
        empty: null,

        text: null,
        big_text: null,
        dict_text: null,
        bin: null,
        big_bin: null,
        fixed4: null,
        uid: null,

        d32: null,
        d64: null,
        t32: null,
        t64: null,
        dur: null,
        iv: null,
        ts: null,
        ts_naive: null,

        dec32: null,
        dec64: null,
        dec128: null,
        dec256: null,

        vec: null,
        tags: null,
        big_tags: null,
        nested: null,
        attrs: null,
      },
      {
        id: 3n,
        u64: 0n,
        i8: 127,
        i16: 32767,
        u8: 0,
        u16: 0,
        u32: 0,
        f32: -0.25,
        f64: -0.125,
        f16: 0.5,
        flag: false,
        empty: null,

        text: "한국어 🚀",
        big_text: "서울",
        dict_text: "cat-a",
        bin: new Uint8Array([255]),
        big_bin: new Uint8Array([42]),
        fixed4: new Uint8Array([0, 0, 0, 1]),
        uid: new Uint8Array(16).fill(0xab),

        d32: new Date("1969-12-31T12:00:00Z"), // pre-epoch negative date (-1 day)
        d64: -86_400_000n,
        t32: 0,
        t64: 0n,
        dur: -1000n,
        iv: new Uint8Array(16),
        ts: new Date("1969-12-31T23:59:59.500Z"), // pre-epoch negative timestamp
        ts_naive: 0n,

        dec32: "-0.05",
        dec64: "-0.001",
        dec128: "0.00",
        dec256: "-0.0001",

        vec: [0.5, 1.5, 2.5, 3.5],
        tags: [],
        big_tags: [],
        nested: { code: 404, note: null },
        attrs: { k: 99 },
      },
    ];

    const buf = await writeParquetToBuffer(fullSchema, rows, {
      compression: "zstd",
      dataPageVersion: "v2",
      pageChecksums: true,
      keyValueMetadata: { app: "unit-test" },
    });

    const meta = readMetadataSync(buf);
    assert.equal(meta.numRows, 3);
    assert.equal(meta.keyValueMetadata["author"], "par1-test");
    assert.equal(meta.keyValueMetadata["app"], "unit-test");
    assert.equal(meta.schema.fields[0].fieldId, 1);

    const out = await readParquetRows(buf, {
      schemaHint: fullSchema,
      verifyChecksums: true,
      int64: "bigint",
      timestamps: "date",
      decimal: "string",
      float16: "number",
      uuid: "string",
    });

    assert.equal(out.length, 3);
    assert.equal(out[0].id, 1n);
    assert.equal(out[0].u64, 10n);
    assert.equal(out[0].i8, -128);
    assert.equal(out[0].i16, -32768);
    assert.equal(out[0].u8, 255);
    assert.equal(out[0].u16, 65535);
    assert.equal(out[0].u32, 4294967295);
    assert.equal(out[0].f32, 1.5);
    assert.equal(out[0].f64, 3.141592653589793);
    assert.equal(out[0].f16, -2.0);
    assert.equal(out[0].flag, true);
    assert.equal(out[0].empty, null);

    assert.equal(out[0].text, "hello");
    assert.equal(out[0].big_text, "large-hello");
    assert.equal(out[0].dict_text, "cat-a");
    assert.deepEqual(Array.from(out[0].bin), [1, 2, 3]);
    assert.deepEqual(Array.from(out[0].big_bin), [9, 8, 7]);
    assert.deepEqual(Array.from(out[0].fixed4), [10, 20, 30, 40]);
    assert.equal(out[0].uid, "10111213-1415-1617-1819-1a1b1c1d1e1f");

    assert.equal(out[0].d32.toISOString(), "2025-01-02T00:00:00.000Z");
    assert.equal(out[0].d64.toISOString(), "2025-01-02T12:34:56.789Z");
    assert.equal(out[0].t32, 3_600_000);
    assert.equal(out[0].t64, 3_600_000_000n);
    assert.equal(out[0].dur, 500_000n);
    assert.deepEqual(Array.from(out[0].iv), Array.from(ivBytes));
    assert.equal(out[0].ts.toISOString(), "2025-01-01T00:00:01.000Z");
    assert.equal(out[0].ts_naive.toISOString(), "2025-06-15T08:00:00.000Z");

    assert.equal(out[0].dec32, "123.45");
    assert.equal(out[0].dec64, "9999999999.125");
    assert.equal(out[0].dec128, "-9876543210.25");
    assert.equal(out[0].dec256, "1234567890123456789012345678901234567890.1234");

    assert.deepEqual(Array.from(out[0].vec), [1, 2, 3, 4]);
    assert.deepEqual(out[0].tags, ["a", null, "서울"]);
    assert.deepEqual(out[0].big_tags, [10, null, 30]);
    assert.deepEqual(out[0].nested, { code: 200, note: "ok" });
    assert.equal(out[0].attrs.get("x"), 1);
    assert.equal(out[0].attrs.get("y"), null);

    // Row 1 nulls + max u64
    assert.equal(out[1].u64, 18446744073709551615n);
    assert.equal(out[1].f32, null);
    assert.equal(out[1].dec256, null);
    assert.equal(out[1].vec, null);
    assert.equal(out[1].nested, null);
    assert.equal(out[1].attrs, null);

    // Row 2 pre-epoch dates/timestamps + record map + unicode
    assert.equal(out[2].text, "한국어 🚀");
    assert.equal(out[2].uid, "abababab-abab-abab-abab-abababababab");
    assert.equal(out[2].d32.toISOString(), "1969-12-31T00:00:00.000Z");
    assert.equal(out[2].ts.toISOString(), "1969-12-31T23:59:59.500Z");
    assert.equal(out[2].dec32, "-0.05");
    assert.equal(out[2].dec64, "-0.001");
    assert.equal(out[2].dec128, "0.00");
    assert.equal(out[2].dec256, "-0.0001");
    assert.deepEqual(Array.from(out[2].vec), [0.5, 1.5, 2.5, 3.5]);
    assert.deepEqual(out[2].tags, []);
    assert.deepEqual(out[2].big_tags, []);
    assert.deepEqual(out[2].nested, { code: 404, note: null });
    assert.equal(out[2].attrs.get("k"), 99);
  });

  it("supports list-view schema roundtrip", async () => {
    const lvSchema = {
      fields: [
        {
          name: "items",
          type: {
            kind: "list-view",
            item: { name: "item", type: { kind: "int32" }, nullable: false },
          },
          nullable: true,
        },
      ],
    };

    const bytes = writeParquetToBufferSync(lvSchema, {
      items: [[1, 2], null, [], [3, 4, 5]],
    });

    const out = await readParquetRows(bytes);
    assert.deepEqual(out, [
      { items: [1, 2] },
      { items: null },
      { items: [] },
      { items: [3, 4, 5] },
    ]);
  });

  it("handles 0-row files and zero-width fixedList(0) columns", async () => {
    const simple = schema({ id: p.int32(), name: p.utf8() });
    const emptySync = writeParquetToBufferSync(simple, []);
    assert.equal(readMetadataSync(emptySync).numRows, 0);
    assert.deepEqual(await readParquetRows(emptySync), []);

    const emptyAsync = await writeParquetToBuffer(simple, { id: new Int32Array(0), name: [] });
    assert.equal(readMetadataSync(emptyAsync).numRows, 0);
    assert.deepEqual(await readParquetRows(emptyAsync), []);

    // Zero-width fixedList(0) column first resolves row count from sibling column.
    const zwSchema = schema({ empty: p.fixedList(p.int32(), 0), id: p.int32() });
    const zwBytes = writeParquetToBufferSync(zwSchema, {
      empty: new Int32Array(0),
      id: new Int32Array([1, 2, 3]),
    });
    assert.equal(readMetadataSync(zwBytes).numRows, 3);
  });

  it("round-trips timestamps: 'number' in Unix ms and date32 day counts across all TimeUnits", async () => {
    const tsSchema = schema({
      s: p.timestamp("second", "UTC"),
      ms: p.timestamp("millisecond", "UTC"),
      us: p.timestamp("microsecond", "UTC"),
      ns: p.timestamp("nanosecond", "UTC"),
      day: p.date32(),
    });

    const t2026 = Date.UTC(2026, 2, 15, 9, 30, 45);
    const tPreEpoch = Date.UTC(1969, 11, 31, 23, 59, 59);
    const buf1 = writeParquetToBufferSync(tsSchema, [
      { s: t2026, ms: t2026, us: t2026, ns: t2026, day: new Date("2026-01-01T00:00:00Z") },
      { s: tPreEpoch, ms: tPreEpoch, us: tPreEpoch, ns: tPreEpoch, day: new Date("1970-01-02T00:00:00Z") },
    ]);

    const readAsNumbers = await readParquetRows(buf1, {
      requestedSchema: tsSchema,
      timestamps: "number",
    });
    assert.deepEqual(readAsNumbers, [
      { s: t2026, ms: t2026, us: t2026, ns: t2026, day: 20454 },
      { s: tPreEpoch, ms: tPreEpoch, us: tPreEpoch, ns: tPreEpoch, day: 1 },
    ]);

    // Writing rows read with timestamps: "number" straight back must preserve exact instants & dates.
    const buf2 = writeParquetToBufferSync(tsSchema, readAsNumbers);
    const readAsDates = await readParquetRows(buf2, {
      requestedSchema: tsSchema,
      timestamps: "date",
    });
    assert.equal(readAsDates[0].s.toISOString(), "2026-03-15T09:30:45.000Z");
    assert.equal(readAsDates[0].ms.toISOString(), "2026-03-15T09:30:45.000Z");
    assert.equal(readAsDates[0].us.toISOString(), "2026-03-15T09:30:45.000Z");
    assert.equal(readAsDates[0].ns.toISOString(), "2026-03-15T09:30:45.000Z");
    assert.equal(readAsDates[0].day.toISOString(), "2026-01-01T00:00:00.000Z");
    assert.equal(readAsDates[1].us.toISOString(), "1969-12-31T23:59:59.000Z");
    assert.equal(readAsDates[1].day.toISOString(), "1970-01-02T00:00:00.000Z");
  });
});
