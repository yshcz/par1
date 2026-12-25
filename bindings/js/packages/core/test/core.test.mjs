import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { ParquetError, isParquetError } from "../dist/index.js";
import * as corePublic from "../dist/index.js";
import {
  abortError,
  raceWithAbort,
  sliceBitmap,
  throwIfAborted,
  toParquetError,
} from "../dist/internal.js";

describe("@par1/core", () => {
  it("preserves error codes and causes across duplicate ParquetError copies and realms", () => {
    const err = new ParquetError("invalid-input", "bad value");
    assert.equal(isParquetError(err), true);
    assert.equal(err.code, "invalid-input");
    assert.equal(err.name, "ParquetError");

    // Public entrypoint must not leak internal helpers.
    for (const internalName of [
      "abortError",
      "throwIfAborted",
      "raceWithAbort",
      "toParquetError",
      "COLUMN_BATCH_BRAND",
      "isColumnBatchLike",
      "sliceBitmap",
    ]) {
      assert.equal(internalName in corePublic, false, `Unexpected public export ${internalName}`);
    }

    // Simulated error produced by a second installed copy of @par1/core.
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

  it("handles abort racing and LSB bitmap slicing", async () => {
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
