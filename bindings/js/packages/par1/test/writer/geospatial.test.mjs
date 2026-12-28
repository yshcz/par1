import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  createParquetWriter,
  openParquet,
  p,
  readMetadataSync,
  readParquet,
  readParquetRows,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";

/** Builds a little-endian ISO WKB 2D Point(x, y). */
function wkbPoint(x, y) {
  const buf = new ArrayBuffer(21);
  const view = new DataView(buf);
  view.setUint8(0, 1); // little-endian
  view.setUint32(1, 1, true); // wkbPoint
  view.setFloat64(5, x, true);
  view.setFloat64(13, y, true);
  return new Uint8Array(buf);
}

/** Builds a little-endian ISO WKB 3D PointZ(x, y, z). */
function wkbPointZ(x, y, z) {
  const buf = new ArrayBuffer(29);
  const view = new DataView(buf);
  view.setUint8(0, 1);
  view.setUint32(1, 1001, true); // wkbPointZ
  view.setFloat64(5, x, true);
  view.setFloat64(13, y, true);
  view.setFloat64(21, z, true);
  return new Uint8Array(buf);
}

/** Builds a little-endian ISO WKB 4D PointZM(x, y, z, m). */
function wkbPointZM(x, y, z, m) {
  const buf = new ArrayBuffer(37);
  const view = new DataView(buf);
  view.setUint8(0, 1);
  view.setUint32(1, 3001, true); // wkbPointZM
  view.setFloat64(5, x, true);
  view.setFloat64(13, y, true);
  view.setFloat64(21, z, true);
  view.setFloat64(29, m, true);
  return new Uint8Array(buf);
}

/** Builds a little-endian ISO WKB 2D LineString from `[x, y]` coordinate pairs. */
function wkbLineString(points) {
  const buf = new ArrayBuffer(9 + points.length * 16);
  const view = new DataView(buf);
  view.setUint8(0, 1);
  view.setUint32(1, 2, true); // wkbLineString
  view.setUint32(5, points.length, true);
  let off = 9;
  for (const [x, y] of points) {
    view.setFloat64(off, x, true);
    view.setFloat64(off + 8, y, true);
    off += 16;
  }
  return new Uint8Array(buf);
}

describe("@par1/par1 geospatial schema and WKB round-trip", () => {
  it("round-trips GEOMETRY and GEOGRAPHY schemas, nested/dict columns, and ColumnBatches", async () => {
    const customCrs = JSON.stringify({
      type: "ProjectedCRS",
      name: "Test Projected",
      id: { authority: "EPSG", code: 3857 },
    });

    const geoSchema = {
      fields: [
        { name: "id", type: { kind: "int32" }, nullable: false },
        { name: "geom_default", type: { kind: "geometry" }, nullable: true },
        { name: "geom_crs", type: { kind: "geometry", crs: "OGC:CRS84" }, nullable: true },
        {
          name: "geom_projjson",
          type: { kind: "geometry", crs: "projjson:custom_crs" },
          nullable: true,
        },
        {
          name: "geom_large",
          type: { kind: "geometry", crs: "EPSG:4326", layout: "large-binary" },
          nullable: true,
        },
        { name: "geog_default", type: { kind: "geography" }, nullable: true },
        {
          name: "geog_karney",
          type: { kind: "geography", crs: "OGC:CRS84", algorithm: "karney" },
          nullable: true,
        },
        {
          name: "dict_geom",
          type: {
            kind: "dictionary",
            key: "int32",
            value: { kind: "geometry", crs: "EPSG:4326" },
          },
          nullable: true,
        },
        {
          name: "nested_geom",
          type: {
            kind: "struct",
            fields: [{ name: "loc", type: { kind: "geometry" }, nullable: true }],
          },
          nullable: true,
        },
        {
          name: "list_geog",
          type: {
            kind: "list",
            item: {
              name: "item",
              type: { kind: "geography", algorithm: "vincenty" },
              nullable: true,
            },
          },
          nullable: true,
        },
      ],
      metadata: { custom_crs: customCrs },
    };

    const ptSeoul = wkbPoint(126.978, 37.5665);
    const ptBusan = wkbPoint(129.0756, 35.1796);
    const ptTokyo = wkbPoint(139.6917, 35.6895);

    const rows = [
      {
        id: 1,
        geom_default: ptSeoul,
        geom_crs: ptSeoul,
        geom_projjson: ptSeoul,
        geom_large: ptSeoul,
        geog_default: ptSeoul,
        geog_karney: ptSeoul,
        dict_geom: ptSeoul,
        nested_geom: { loc: ptSeoul },
        list_geog: [ptSeoul, null, ptBusan],
      },
      {
        id: 2,
        geom_default: null,
        geom_crs: ptBusan,
        geom_projjson: null,
        geom_large: ptBusan,
        geog_default: null,
        geog_karney: ptBusan,
        dict_geom: ptSeoul,
        nested_geom: null,
        list_geog: [],
      },
      {
        id: 3,
        geom_default: ptTokyo,
        geom_crs: null,
        geom_projjson: ptTokyo,
        geom_large: null,
        geog_default: ptTokyo,
        geog_karney: null,
        dict_geom: null,
        nested_geom: { loc: null },
        list_geog: null,
      },
    ];

    const bytesSync = writeParquetToBufferSync(geoSchema, rows);
    const bytesParallel = await writeParquetToBuffer(geoSchema, rows, {
      parallelColumns: true,
      maxRowGroupRows: 2,
    });

    for (const [label, bytes] of [
      ["sync", bytesSync],
      ["parallel", bytesParallel],
    ]) {
      const meta = readMetadataSync(bytes);
      assert.equal(meta.numRows, 3, `${label}: row count`);

      const byName = new Map(meta.schema.fields.map((f) => [f.name, f.type]));
      assert.deepEqual(byName.get("geom_default"), { kind: "geometry", crs: null });
      assert.deepEqual(byName.get("geom_crs"), { kind: "geometry", crs: "OGC:CRS84" });
      assert.deepEqual(byName.get("geom_projjson"), {
        kind: "geometry",
        crs: "projjson:custom_crs",
      });
      assert.deepEqual(byName.get("geom_large"), { kind: "geometry", crs: "EPSG:4326" });
      assert.deepEqual(byName.get("geog_default"), {
        kind: "geography",
        crs: null,
        algorithm: null,
      });
      assert.deepEqual(byName.get("geog_karney"), {
        kind: "geography",
        crs: "OGC:CRS84",
        algorithm: "karney",
      });
      assert.deepEqual(byName.get("dict_geom"), { kind: "geometry", crs: "EPSG:4326" });
      assert.deepEqual(byName.get("nested_geom"), {
        kind: "struct",
        fields: [{ name: "loc", type: { kind: "geometry", crs: null }, nullable: true }],
      });
      assert.deepEqual(byName.get("list_geog"), {
        kind: "list",
        item: {
          name: "item",
          type: { kind: "geography", crs: null, algorithm: "vincenty" },
          nullable: true,
        },
      });

      // Read as ColumnBatches and verify zero-copy batch pass-through round-trip
      // using the file's own exported schema (including metadata).
      const file = await openParquet(bytes);
      let batches;
      try {
        batches = await readParquet(bytes, { requestedSchema: file.schema });
      } finally {
        file.close();
      }

      assert.ok(batches.length >= 1, `${label}: at least one batch`);
      const geomCol = batches[0].column("geom_default");
      assert.equal(geomCol.kind, "binary");

      const reEncoded = await writeParquetToBuffer(batches[0].schema, batches);
      const reMeta = readMetadataSync(reEncoded);
      assert.deepEqual(reMeta.schema.fields, meta.schema.fields);
      assert.equal(reMeta.schema.metadata?.custom_crs, customCrs);

      const decoded = await readParquetRows(reEncoded);
      assert.deepEqual(decoded, rows, `${label}: WKB rows round-trip`);
    }
  });

  it("supports columnar writes, requestedSchema binary layout, and null/binary filters on geospatial columns", async () => {
    const ptA = wkbPoint(1.0, 2.0);
    const ptB = wkbPoint(3.0, 4.0);
    const geoSchema = {
      fields: [
        { name: "id", type: { kind: "int32" }, nullable: false },
        {
          name: "geom",
          type: { kind: "geometry", crs: "OGC:CRS84", layout: "binary-view" },
          nullable: true,
        },
        {
          name: "geog",
          type: { kind: "geography", algorithm: "spherical" },
          nullable: true,
        },
      ],
    };

    const bytes = await writeParquetToBuffer(geoSchema, {
      id: new Int32Array([10, 20, 30]),
      geom: [ptA, null, ptB],
      geog: [ptA, ptB, null],
    });

    // Explicit requestedSchema with large-binary layout preserves layout tag on output schema.
    const largeReq = {
      fields: [
        { name: "id", type: { kind: "int32" }, nullable: false },
        {
          name: "geom",
          type: { kind: "geometry", crs: "OGC:CRS84", layout: "large-binary" },
          nullable: true,
        },
      ],
    };
    const batches = await readParquet(bytes, { requestedSchema: largeReq });
    assert.deepEqual(batches[0].schema.fields[1].type, {
      kind: "geometry",
      crs: "OGC:CRS84",
      layout: "large-binary",
    });
    assert.equal(batches[0].column("geom").offsets instanceof BigInt64Array, true);

    // Nullability and raw WKB equality/negated filters work on geospatial columns.
    const nullRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom").isNull(),
    });
    assert.deepEqual(nullRows, [{ id: 20 }]);

    const eqRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom").eq(ptB),
    });
    assert.deepEqual(eqRows, [{ id: 30 }]);

    const notEqRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.not(p.col("geog").eq(ptA)),
    });
    // Row 3 has geog = null -> NOT(UNKNOWN) = UNKNOWN -> excluded.
    assert.deepEqual(notEqRows, [{ id: 20 }]);
  });

  it("rejects invalid geospatial schema parameters with invalid-input", () => {
    const badSchemas = [
      {
        fields: [{ name: "g", type: { kind: "geography", algorithm: "geodesic" }, nullable: true }],
      },
      {
        fields: [{ name: "g", type: { kind: "geometry", layout: "fixed" }, nullable: true }],
      },
      {
        fields: [{ name: "g", type: { kind: "geometry", crs: 4326 }, nullable: true }],
      },
    ];

    for (const s of badSchemas) {
      assert.throws(
        () => writeParquetToBufferSync(s, [{ g: wkbPoint(0, 0) }]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }
  });

  it("exposes per-chunk geospatialStatistics in FileMetadata for 2D/3D/4D GEOMETRY and omits when disabled", () => {
    const s = p.schema({
      id: p.int32(),
      geom2d: p.geometry({ crs: "OGC:CRS84" }).nullable(),
      geom3d: p.geometry().nullable(),
      geom4d: p.geometry().nullable(),
      geog: p.geography({ algorithm: "spherical" }).nullable(),
    });

    const rows = [
      {
        id: 1,
        geom2d: wkbPoint(10, 20),
        geom3d: wkbPointZ(1, 2, 100),
        geom4d: wkbPointZM(-5, 5, 10, 0.5),
        geog: wkbPoint(10, 20),
      },
      {
        id: 2,
        geom2d: wkbLineString([
          [30, -10],
          [40, 50],
        ]),
        geom3d: wkbPointZ(4, -3, 250),
        geom4d: wkbPointZM(15, 25, 30, 2.5),
        geog: null,
      },
    ];

    const bytes = writeParquetToBufferSync(s, rows);
    const meta = readMetadataSync(bytes);
    const cols = new Map(meta.rowGroups[0].columns.map((c) => [c.path.join("."), c]));

    assert.equal(cols.get("id").geospatialStatistics, undefined);
    assert.deepEqual(cols.get("geom2d").geospatialStatistics, {
      bbox: { xmin: 10, xmax: 40, ymin: -10, ymax: 50 },
      geospatialTypes: [1, 2],
    });
    assert.deepEqual(cols.get("geom3d").geospatialStatistics, {
      bbox: { xmin: 1, xmax: 4, ymin: -3, ymax: 2, zmin: 100, zmax: 250 },
      geospatialTypes: [1001],
    });
    assert.deepEqual(cols.get("geom4d").geospatialStatistics, {
      bbox: { xmin: -5, xmax: 15, ymin: 5, ymax: 25, zmin: 10, zmax: 30, mmin: 0.5, mmax: 2.5 },
      geospatialTypes: [3001],
    });
    // Default writer policy omits geospatial statistics for GEOGRAPHY columns.
    assert.equal(cols.get("geog").geospatialStatistics, undefined);

    // StatisticsLevel::None suppresses geospatialStatistics on GEOMETRY columns too.
    const noStatsBytes = writeParquetToBufferSync(s, rows, { statistics: "none" });
    const noStatsMeta = readMetadataSync(noStatsBytes);
    for (const c of noStatsMeta.rowGroups[0].columns) {
      assert.equal(c.geospatialStatistics, undefined);
    }
  });

  it("prunes row groups and evaluates 2D/3D/4D, wraparound, OR/NOT, and GEOGRAPHY bboxIntersects filters", async () => {
    const s = p.schema({
      id: p.int32(),
      geom: p.geometry({ crs: "OGC:CRS84" }).nullable(),
      geom4d: p.geometry().nullable(),
      geog: p.geography({ algorithm: "spherical" }).nullable(),
    });

    // 4 row groups of 2 rows each: RG0 Seoul, RG1 London + NULL, RG2 US East, RG3 Pacific wraparound.
    const rows = [
      {
        id: 1,
        geom: wkbPoint(126.98, 37.57),
        geom4d: wkbPointZM(126.98, 37.57, 50, 1.0),
        geog: wkbPoint(126.98, 37.57),
      },
      {
        id: 2,
        geom: wkbPoint(127.05, 37.51),
        geom4d: wkbPointZM(127.05, 37.51, 150, 2.0),
        geog: wkbLineString([
          [126.98, 37.57],
          [127.05, 37.51],
        ]),
      },
      {
        id: 3,
        geom: wkbPoint(-0.12, 51.5),
        geom4d: wkbPointZM(-0.12, 51.5, 20, 5.0),
        geog: wkbPoint(-0.12, 51.5),
      },
      {
        id: 4,
        geom: null,
        geom4d: null,
        geog: null,
      },
      {
        id: 5,
        geom: wkbPoint(-74.0, 40.71),
        geom4d: wkbPointZM(-74.0, 40.71, 300, 9.0),
        geog: wkbPoint(-74.0, 40.71),
      },
      {
        id: 6,
        geom: wkbPoint(-71.06, 42.36),
        geom4d: wkbPointZM(-71.06, 42.36, 15, 3.0),
        geog: wkbPoint(-71.06, 42.36),
      },
      {
        id: 7,
        geom: wkbPoint(178.44, -18.14),
        geom4d: wkbPointZM(178.44, -18.14, 10, 0.5),
        geog: wkbPoint(-179.5, -18.0),
      },
      {
        id: 8,
        geom: wkbPoint(175.0, -17.5),
        geom4d: wkbPointZM(175.0, -17.5, 5, 0.25),
        geog: wkbPoint(175.0, -17.5),
      },
    ];

    const bytes = writeParquetToBufferSync(s, rows, { maxRowGroupRows: 2 });
    const seoulBox = { xmin: 126.0, xmax: 128.0, ymin: 37.0, ymax: 38.0 };
    const londonBox = { xmin: -1.0, xmax: 1.0, ymin: 51.0, ymax: 52.0 };
    const nyBox = { xmin: -75.0, xmax: -73.0, ymin: 40.0, ymax: 41.0 };

    // Top-level bboxIntersects prunes all 3 non-matching row groups via geospatialStatistics.
    const file = await openParquet(bytes);
    try {
      const scan = file.scan({
        columns: ["id"],
        filter: p.col("geom").bboxIntersects(seoulBox),
      });
      const ids = [];
      for await (const batch of scan) {
        ids.push(...batch.toRows().map((r) => r.id));
      }
      assert.deepEqual(ids, [1, 2]);
      assert.equal(scan.metrics().rowGroupsPruned, 3);

      // Disabling rowGroupStats pruning returns identical rows with zero pruned groups.
      const unpruned = file.scan({
        columns: ["id"],
        filter: p.col("geom").bboxIntersects(seoulBox),
        pruning: { rowGroupStats: false },
      });
      const unprunedIds = [];
      for await (const batch of unpruned) {
        unprunedIds.push(...batch.toRows().map((r) => r.id));
      }
      assert.deepEqual(unprunedIds, [1, 2]);
      assert.equal(unpruned.metrics().rowGroupsPruned, 0);
    } finally {
      file.close();
    }

    // Object shorthand ($bboxIntersects) + $orNull / .orNull().
    const shorthandRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: { geom: { $bboxIntersects: seoulBox } },
    });
    assert.deepEqual(shorthandRows, [{ id: 1 }, { id: 2 }]);

    const orNullRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: { geom: { $bboxIntersects: seoulBox, $orNull: true } },
    });
    assert.deepEqual(orNullRows, [{ id: 1 }, { id: 2 }, { id: 4 }]);

    const dslOrNull = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom").bboxIntersects(londonBox).orNull(),
    });
    assert.deepEqual(dslOrNull, [{ id: 3 }, { id: 4 }]);

    // Compound OR and SQL 3-valued NOT (row 4 is NULL -> NOT(UNKNOWN) = UNKNOWN -> excluded).
    const orRows = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.or(p.col("geom").bboxIntersects(seoulBox), p.col("geom").bboxIntersects(nyBox)),
    });
    assert.deepEqual(orRows, [{ id: 1 }, { id: 2 }, { id: 5 }]);

    const notLondon = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.not(p.col("geom").bboxIntersects(londonBox)),
    });
    assert.deepEqual(notLondon, [{ id: 1 }, { id: 2 }, { id: 5 }, { id: 6 }, { id: 7 }, { id: 8 }]);

    // 3D Z and 4D M bounding-box queries.
    const zFiltered = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom4d").bboxIntersects({
        xmin: 126,
        xmax: 128,
        ymin: 37,
        ymax: 38,
        zmin: 100,
        zmax: 200,
      }),
    });
    assert.deepEqual(zFiltered, [{ id: 2 }]);

    const zmFiltered = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom4d").bboxIntersects({
        xmin: -180,
        xmax: 180,
        ymin: -90,
        ymax: 90,
        zmin: 200,
        zmax: 400,
        mmin: 8,
        mmax: 10,
      }),
    });
    assert.deepEqual(zmFiltered, [{ id: 5 }]);

    // Antimeridian wraparound box (xmin > xmax) matches x >= 170 OR x <= -170.
    const wrapBox = { xmin: 170, xmax: -170, ymin: -20, ymax: -15 };
    const wrapGeom = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geom").bboxIntersects(wrapBox),
    });
    assert.deepEqual(wrapGeom, [{ id: 7 }, { id: 8 }]);

    // GEOGRAPHY evaluates Points accurately and fails closed on non-empty LineStrings (id=2).
    const wrapGeog = await readParquetRows(bytes, {
      columns: ["id"],
      filter: p.col("geog").bboxIntersects(wrapBox),
    });
    assert.deepEqual(wrapGeog, [{ id: 2 }, { id: 7 }, { id: 8 }]);
  });

  it("rejects invalid BoundingBox inputs and bboxIntersects on non-geospatial columns", async () => {
    const s = p.schema({
      id: p.int32(),
      raw: p.binary().nullable(),
      geom: p.geometry().nullable(),
    });
    const bytes = writeParquetToBufferSync(s, [
      { id: 1, raw: wkbPoint(1, 2), geom: wkbPoint(1, 2) },
    ]);

    const badBoxes = [
      null,
      123,
      { minX: 0, xmax: 1, ymin: 0, ymax: 1 },
      { xmin: 0, xmax: 1, ymin: 0 },
      { xmin: 0, xmax: 1, ymin: 0, ymax: 1, zmin: 0 },
      { xmin: 0, xmax: 1, ymin: 0, ymax: 1, mmax: 10 },
      { xmin: 0, xmax: 1, ymin: 0, ymax: 1, zmin: "0", zmax: 1 },
    ];
    for (const bad of badBoxes) {
      assert.throws(
        () => p.col("geom").bboxIntersects(bad),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Domain-invalid query boxes (NaN, ymin > ymax, zmin > zmax) fail at scan validation.
    for (const domainBad of [
      { xmin: Number.NaN, xmax: 1, ymin: 0, ymax: 1 },
      { xmin: 0, xmax: 1, ymin: 5, ymax: 1 },
      { xmin: 0, xmax: 1, ymin: 0, ymax: 1, zmin: 10, zmax: 2 },
    ]) {
      await assert.rejects(
        readParquetRows(bytes, { filter: p.col("geom").bboxIntersects(domainBad) }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }

    // Plain binary and integer columns reject bboxIntersects with invalid-input.
    for (const colName of ["raw", "id"]) {
      await assert.rejects(
        readParquetRows(bytes, {
          filter: p.col(colName).bboxIntersects({ xmin: 0, xmax: 10, ymin: 0, ymax: 10 }),
        }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    }
  });

  it("enforces geospatial type compatibility when writing reader ColumnBatches and ColumnViews", async () => {
    const lineArc = wkbLineString([
      [-60, 45],
      [60, 45],
    ]);
    const pt = wkbPoint(10, 20);

    const geogKarneySchema = p.schema({
      g: p.geography({ crs: "OGC:CRS84", algorithm: "karney" }).nullable(),
    });
    const geogSphericalSchema = p.schema({
      g: p.geography({ crs: "OGC:CRS84" }).nullable(),
    });
    const geomDefaultSchema = p.schema({ g: p.geometry().nullable() });
    const geogThomasSchema = p.schema({
      g: p.geography({ crs: "OGC:CRS84", algorithm: "thomas" }).nullable(),
    });
    const geog3857Schema = p.schema({
      g: p.geography({ crs: "EPSG:3857", algorithm: "karney" }).nullable(),
    });
    const geog4326Schema = p.schema({
      g: p.geography({ crs: "EPSG:4326", algorithm: "karney" }).nullable(),
    });
    const plainBinarySchema = p.schema({ g: p.binary().nullable() });

    const karneyBytes = writeParquetToBufferSync(geogKarneySchema, [
      { g: lineArc },
      { g: pt },
      { g: null },
    ]);
    const karneyBatches = await readParquet(karneyBytes);
    const geomBytes = writeParquetToBufferSync(geomDefaultSchema, [{ g: pt }]);
    const geomBatches = await readParquet(geomBytes);

    // Incompatible batch -> target pairs must be rejected across sync, async, parallel,
    // streaming writeBatch, direct ColumnView writeColumns, and sliced batches.
    for (const [label, targetSchema] of [
      ["Geography -> Geometry", geomDefaultSchema],
      ["Geography(Karney) -> Geography(Thomas)", geogThomasSchema],
      ["Geography(Karney) -> Geography(Spherical)", geogSphericalSchema],
      ["Geography(CRS84) -> Geography(EPSG:3857)", geog3857Schema],
    ]) {
      assert.throws(
        () => writeParquetToBufferSync(targetSchema, karneyBatches),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (sync)`,
      );
      await assert.rejects(
        writeParquetToBuffer(targetSchema, karneyBatches),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (async)`,
      );
      await assert.rejects(
        writeParquetToBuffer(targetSchema, karneyBatches, { parallelColumns: true }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (parallel)`,
      );
      assert.throws(
        () => writeParquetToBufferSync(targetSchema, { g: karneyBatches[0].column("g") }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (writeColumns ColumnView)`,
      );
      assert.throws(
        () => writeParquetToBufferSync(targetSchema, [karneyBatches[0].slice(0, 1)]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (sliced ColumnBatch)`,
      );
      assert.throws(
        () => writeParquetToBufferSync(targetSchema, [karneyBatches[0].slice(0, 0)]),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label} (0-row sliced ColumnBatch)`,
      );
    }

    // Streaming writer rejects mismatched batch cleanly without poisoning subsequent valid writes.
    const chunks = [];
    const sink = {
      async write(chunk) {
        chunks.push(new Uint8Array(chunk));
      },
    };
    const writer = await createParquetWriter(sink, geomDefaultSchema);
    await assert.rejects(
      writer.writeBatch(karneyBatches[0]),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    await writer.writeBatch(geomBatches[0]);
    const finishMeta = await writer.close();
    assert.equal(finishMeta.numRows, 1);

    // Compatible pairs: canonical CRS alias (CRS84 <-> EPSG:4326) and Geography -> plain Binary.
    const aliasOut = writeParquetToBufferSync(geog4326Schema, karneyBatches);
    assert.equal(readMetadataSync(aliasOut).numRows, 3);
    const plainOut = await writeParquetToBuffer(plainBinarySchema, karneyBatches);
    assert.equal(readMetadataSync(plainOut).numRows, 3);

    // Mixing Geography and Geometry batches into a single plain Binary chunk is rejected.
    await assert.rejects(
      writeParquetToBuffer(plainBinarySchema, [karneyBatches[0], geomBatches[0]]),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Raw Uint8Array rows/columns still use the target schema directly.
    const rawOut = writeParquetToBufferSync(geomDefaultSchema, [{ g: lineArc }]);
    assert.equal(readMetadataSync(rawOut).numRows, 1);

    // Nested struct, list, and dictionary geospatial mismatches are also caught.
    const nestedGeogSchema = p.schema({
      s: p.struct({ loc: p.geography({ algorithm: "karney" }).nullable() }).nullable(),
      l: p.list(p.geography().nullable()).nullable(),
      d: p.dict("int32", p.geography({ algorithm: "karney" }).nullable()),
    });
    const nestedGeomSchema = p.schema({
      s: p.struct({ loc: p.geometry().nullable() }).nullable(),
      l: p.list(p.geometry().nullable()).nullable(),
      d: p.dict("int32", p.geometry().nullable()),
    });
    const nestedBytes = writeParquetToBufferSync(nestedGeogSchema, [
      { s: { loc: pt }, l: [pt], d: pt },
    ]);
    const nestedBatches = await readParquet(nestedBytes, { requestedSchema: nestedGeogSchema });
    assert.throws(
      () => writeParquetToBufferSync(nestedGeomSchema, nestedBatches),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => writeParquetToBufferSync(geomDefaultSchema, { g: nestedBatches[0].column("s.loc") }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("supports bboxIntersects when native GEOMETRY/GEOGRAPHY columns are requested as raw Binary variants", async () => {
    const ptIn = wkbPoint(2, 3);
    const ptOut = wkbPoint(50, 50);
    const arcLine = wkbLineString([
      [-60, 45],
      [60, 45],
    ]);

    const writeSchema = p.schema({
      id: p.int32(),
      geom: p.geometry({ crs: "OGC:CRS84" }).nullable(),
      geog: p.geography({ algorithm: "spherical" }).nullable(),
      plain: p.binary().nullable(),
    });
    const bytes = writeParquetToBufferSync(writeSchema, [
      { id: 1, geom: ptIn, geog: ptIn, plain: ptIn },
      { id: 2, geom: null, geog: null, plain: null },
      { id: 3, geom: ptOut, geog: arcLine, plain: ptOut },
    ]);

    const boxIn = { xmin: 0, xmax: 10, ymin: 0, ymax: 10 };
    const northBox = { xmin: -10, xmax: 10, ymin: 55, ymax: 65 };

    const rawBinSchemas = [
      ["binary", p.schema({ id: p.int32(), geom: p.binary().nullable(), geog: p.binary().nullable(), plain: p.binary().nullable() })],
      ["large-binary", p.schema({ id: p.int32(), geom: p.largeBinary().nullable(), geog: p.largeBinary().nullable(), plain: p.largeBinary().nullable() })],
      [
        "binary-view",
        {
          fields: [
            { name: "id", type: { kind: "int32" }, nullable: false },
            { name: "geom", type: { kind: "binary-view" }, nullable: true },
            { name: "geog", type: { kind: "binary-view" }, nullable: true },
            { name: "plain", type: { kind: "binary-view" }, nullable: true },
          ],
        },
      ],
      [
        "dictionary<binary>",
        p.schema({
          id: p.int32(),
          geom: p.dict("int32", p.binary().nullable()),
          geog: p.dict("int32", p.binary().nullable()),
          plain: p.dict("int32", p.binary().nullable()),
        }),
      ],
    ];

    for (const [label, reqSchema] of rawBinSchemas) {
      // Standalone pushdown on GEOMETRY requested as raw binary.
      const geomRows = await readParquetRows(bytes, {
        requestedSchema: reqSchema,
        columns: ["id"],
        filter: p.col("geom").bboxIntersects(boxIn),
      });
      assert.deepEqual(geomRows, [{ id: 1 }], `${label}: geom pushdown`);

      // Residual NOT(bboxIntersects) on GEOMETRY requested as raw binary (NULL excluded).
      const notGeomRows = await readParquetRows(bytes, {
        requestedSchema: reqSchema,
        columns: ["id"],
        filter: p.not(p.col("geom").bboxIntersects(boxIn)),
      });
      assert.deepEqual(notGeomRows, [{ id: 3 }], `${label}: geom residual NOT`);

      // GEOGRAPHY requested as raw binary preserves fail-closed LineString semantics in both
      // pushdown and compound OR queries.
      const geogPushdown = await readParquetRows(bytes, {
        requestedSchema: reqSchema,
        columns: ["id"],
        filter: p.col("geog").bboxIntersects(northBox),
      });
      assert.deepEqual(geogPushdown, [{ id: 3 }], `${label}: geog pushdown fail-closed`);

      const geogOr = await readParquetRows(bytes, {
        requestedSchema: reqSchema,
        columns: ["id"],
        filter: p.or(p.col("geog").bboxIntersects(boxIn), p.col("geog").bboxIntersects(northBox)),
      });
      assert.deepEqual(geogOr, [{ id: 1 }, { id: 3 }], `${label}: geog residual OR`);

      // Unannotated plain binary column still rejects bboxIntersects.
      await assert.rejects(
        readParquetRows(bytes, {
          requestedSchema: reqSchema,
          columns: ["id"],
          filter: p.col("plain").bboxIntersects(boxIn),
        }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
        `${label}: unannotated plain binary rejected`,
      );
    }
  });
});
