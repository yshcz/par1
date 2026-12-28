import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import {
  ParquetError,
  geography,
  geometry,
  int32,
  int64,
  isParquetError,
  map,
  nullType,
  schema,
  string as strType,
  struct,
  utf8,
} from "../dist/index.js";
import * as corePublic from "../dist/index.js";
import * as coreInternal from "../dist/internal.js";
import {
  COLUMN_BATCH_BRAND,
  abortError,
  freezeSchema,
  isColumnBatchLike,
  isUnbrandedBatchLike,
  raceWithAbort,
  sliceBitmap,
  snapshotSchema,
  throwIfAborted,
  toParquetError,
} from "../dist/internal.js";

describe("@par1/core", () => {
  it("constructs deeply frozen schemas without any native binary", () => {
    const events = schema(
      {
        id: int64(),
        city: strType().nullable(),
        empty: nullType(),
        meta: struct({ tag: utf8(), count: int32() }),
      },
      { owner: "analytics" },
    );

    assert.strictEqual(strType, utf8);
    assert.strictEqual(corePublic.null, nullType);
    assert.equal("t" in corePublic, false, "Redundant t namespace must not be exported");
    assert.equal(Object.isFrozen(events), true);
    assert.equal(Object.isFrozen(events.fields), true);
    assert.equal(Object.isFrozen(events.fields[0]), true);
    assert.equal(Object.isFrozen(events.fields[0].type), true);
    assert.equal(Object.isFrozen(events.fields[3].type.fields), true);
    assert.equal(Object.isFrozen(events.metadata), true);

    assert.throws(() => {
      events.fields[0].type.kind = "utf8";
    }, TypeError);

    // Map keys must be non-nullable at construction time.
    assert.throws(
      () => map(strType().nullable(), int32()),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => map(nullType(), int32()),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Public entrypoint must not leak internal helpers.
    for (const internalName of [
      "abortError",
      "throwIfAborted",
      "raceWithAbort",
      "toParquetError",
      "BINARY_SOURCE_TYPE_SYMBOL",
      "COLUMN_BATCH_BRAND",
      "isColumnBatchLike",
      "sliceBitmap",
      "snapshotSchema",
      "freezeSchema",
    ]) {
      assert.equal(internalName in corePublic, false, `Unexpected public export ${internalName}`);
    }

    // Internal subpath must expose only helpers consumed by sibling packages.
    for (const unusedInternal of ["freezeDataType", "freezeField", "registerFrozenSchema"]) {
      assert.equal(
        unusedInternal in coreInternal,
        false,
        `Unused internal helper ${unusedInternal} must not be exported from @par1/core/internal`,
      );
    }
  });

  it("snapshots mutable/getter schemas once and freezes trees safely", () => {
    let reads = 0;
    const dynamic = {
      get fields() {
        reads += 1;
        return [{ name: "x", type: { kind: "int32" }, nullable: false }];
      },
    };

    const snap = snapshotSchema(dynamic);
    assert.equal(reads, 1);
    assert.equal(Object.isFrozen(snap), true);
    assert.equal(Object.isFrozen(snap.fields[0].type), true);
    // Repeated snapshot returns the exact cached frozen instance in O(1).
    assert.strictEqual(snapshotSchema(snap), snap);

    const plain = { fields: [{ name: "a", type: { kind: "utf8" }, nullable: true }] };
    freezeSchema(plain);
    assert.equal(Object.isFrozen(plain.fields[0].type), true);

    const geoPlain = {
      fields: [
        {
          name: "geom",
          type: { kind: "geometry", crs: "EPSG:4326", layout: "large-binary" },
          nullable: true,
        },
        {
          name: "geog",
          type: { kind: "geography", crs: "OGC:CRS84", algorithm: "karney", layout: "binary-view" },
          nullable: true,
        },
      ],
    };
    const geoSnap = snapshotSchema(geoPlain);
    assert.deepEqual(geoSnap.fields[0].type, {
      kind: "geometry",
      crs: "EPSG:4326",
      layout: "large-binary",
    });
    assert.deepEqual(geoSnap.fields[1].type, {
      kind: "geography",
      crs: "OGC:CRS84",
      algorithm: "karney",
      layout: "binary-view",
    });
    assert.equal(Object.isFrozen(geoSnap.fields[0].type), true);
    assert.equal(Object.isFrozen(geoSnap.fields[1].type), true);
  });

  it("constructs deeply frozen geometry() and geography() fields and validates options", () => {
    const s = schema({
      g0: geometry(),
      g1: geometry({ crs: "EPSG:4326", layout: "large-binary" }),
      g2: geometry({ layout: "binary" }).nullable(),
      h0: geography(),
      h1: geography({ crs: "OGC:CRS84", algorithm: "karney", layout: "binary-view" }).nullable(),
    });

    assert.deepEqual(s.fields[0].type, { kind: "geometry", crs: null });
    assert.deepEqual(s.fields[1].type, {
      kind: "geometry",
      crs: "EPSG:4326",
      layout: "large-binary",
    });
    assert.deepEqual(s.fields[2].type, { kind: "geometry", crs: null });
    assert.equal(s.fields[2].nullable, true);
    assert.deepEqual(s.fields[3].type, { kind: "geography", crs: null, algorithm: null });
    assert.deepEqual(s.fields[4].type, {
      kind: "geography",
      crs: "OGC:CRS84",
      algorithm: "karney",
      layout: "binary-view",
    });
    assert.equal(Object.isFrozen(s.fields[1].type), true);
    assert.equal(Object.isFrozen(s.fields[4].type), true);

    assert.throws(
      () => geometry({ srid: 4326 }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => geometry({ crs: 4326 }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => geometry({ layout: "fixed" }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => geography({ edges: "karney" }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => geography({ algorithm: "geodesic" }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("preserves error codes and causes across duplicate ParquetError copies and realms", () => {
    const local = new ParquetError("eof", "truncated footer", { cause: new Error("root") });
    assert.equal(isParquetError(local), true);
    assert.strictEqual(toParquetError(local), local);

    // Simulate a ParquetError constructed by a second copy of @par1/core.
    const rootCause = new Error("s3 412");
    const foreignCopy = new Error("ETag mismatch");
    foreignCopy.name = "ParquetError";
    foreignCopy.code = "io";
    foreignCopy.cause = rootCause;
    Object.defineProperty(foreignCopy, Symbol.for("par1.parquetError"), { value: true });

    assert.equal(isParquetError(foreignCopy), true);

    const normalized = toParquetError(foreignCopy);
    assert.ok(normalized instanceof ParquetError);
    assert.equal(normalized.code, "io");
    assert.equal(normalized.message, "ETag mismatch");
    assert.strictEqual(normalized.cause, rootCause);

    // Unbranded object with an arbitrary code is NOT treated as a ParquetError.
    assert.equal(isParquetError({ name: "ParquetError", code: "io", message: "fake" }), false);
    assert.equal(isParquetError(new Error("plain")), false);

    // Native tagged errors, aborts, and cross-realm objects normalize cleanly.
    const tagged = toParquetError(new Error("[par1:unsupported-codec] zstd disabled"));
    assert.equal(tagged.code, "unsupported-codec");
    assert.equal(tagged.message, "zstd disabled");
    assert.equal(toParquetError(new DOMException("cancel", "AbortError")).code, "aborted");

    // abortError preserves cross-copy ParquetError("aborted") message and cause.
    const abortCause = new Error("upstream cancel");
    const foreignAbort = new Error("foreign abort");
    foreignAbort.name = "ParquetError";
    foreignAbort.code = "aborted";
    foreignAbort.cause = abortCause;
    Object.defineProperty(foreignAbort, Symbol.for("par1.parquetError"), { value: true });

    const ac = new AbortController();
    ac.abort(foreignAbort);
    const mappedAbort = abortError(ac.signal);
    assert.ok(mappedAbort instanceof ParquetError);
    assert.equal(mappedAbort.code, "aborted");
    assert.equal(mappedAbort.message, "foreign abort");
    assert.strictEqual(mappedAbort.cause, abortCause);
  });

  it("handles abort racing, LSB bitmap slicing, and ColumnBatch branding", async () => {
    const ac = new AbortController();
    ac.abort(new Error("stop"));
    assert.throws(
      () => throwIfAborted(ac.signal),
      (err) => err instanceof ParquetError && err.code === "aborted" && err.message === "stop",
    );
    assert.equal(abortError(ac.signal).code, "aborted");

    const live = new AbortController();
    const pending = new Promise(() => {});
    const racePromise = raceWithAbort(pending, live.signal);
    live.abort("cancelled mid-flight");
    await assert.rejects(
      () => racePromise,
      (err) =>
        err instanceof ParquetError &&
        err.code === "aborted" &&
        err.message === "cancelled mid-flight",
    );

    // Bit-shifted LSB bitmap slice: bits [0..10) = 0b10_1101_0101 -> slice [3..9) = 0b01_1010 = 0x1a.
    const raw = new Uint8Array([0b1101_0101, 0b0000_0010]);
    const sliced = sliceBitmap(raw, 3, 6);
    assert.deepEqual(Array.from(sliced), [0b0001_1010]);

    // Branded vs unbranded ColumnBatch detection.
    const fakeBatch = {
      numRows: 1,
      numColumns: 1,
      column() {},
      slice() {},
      toRows() {},
    };
    assert.equal(isColumnBatchLike(fakeBatch), false);
    assert.equal(isUnbrandedBatchLike(fakeBatch), true);

    Object.defineProperty(fakeBatch, COLUMN_BATCH_BRAND, { value: true });
    assert.equal(isColumnBatchLike(fakeBatch), true);
  });

  it("maintains an acyclic dist import graph", () => {
    const distDir = resolve(dirname(fileURLToPath(import.meta.url)), "..", "dist");
    const jsFiles = [];

    const walk = (dir) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) walk(full);
        else if (entry.name.endsWith(".js")) jsFiles.push(full);
      }
    };

    walk(distDir);

    const specRe = /(?:import|export)\s+(?:[^"'`]*?\s+from\s+)?["'](\.[^"']+)["']/g;
    const graph = new Map();

    for (const file of jsFiles) {
      const src = readFileSync(file, "utf8")
        .replace(/\/\*[\s\S]*?\*\//g, "")
        .replace(/\/\/.*$/gm, "");
      graph.set(
        file,
        [...src.matchAll(specRe)].map((m) => resolve(dirname(file), m[1])),
      );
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
          assert.fail(`Circular import in @par1/core dist/: ${cycle.join(" -> ")}`);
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
