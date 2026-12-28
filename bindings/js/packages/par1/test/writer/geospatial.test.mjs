import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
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
});
