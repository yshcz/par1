import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import {
  ParquetError,
  compiledFeatures,
  int64,
  nullType,
  p,
  readMetadataSync,
  schema,
  string as strType,
  utf8,
  version,
} from "@par1/par1";
import * as rootMod from "@par1/par1";
import * as readerMod from "@par1/par1/reader";
import * as writerMod from "@par1/par1/writer";
import { toParquetError } from "@par1/core/internal";
import { resolvePlatformTriple } from "../dist/packages/par1/ts/native/loader.js";
import { resolvePlatformTriple as resolveScriptPlatformTriple } from "../../../scripts/platform.mjs";

describe("@par1/par1 native addon scaffold", () => {
  it("loads native addon and reports version and memoized compiled features", () => {
    assert.equal(version(), "0.2.0");
    const features = compiledFeatures();
    assert.strictEqual(compiledFeatures(), features);
    assert.equal(features.reader, true);
    assert.equal(features.writer, true);
    assert.ok(features.codecs.includes("snappy"));
    assert.ok(features.codecs.includes("zstd"));
    assert.ok(features.codecs.includes("lz4"));
    assert.ok(features.codecs.includes("gzip"));
    assert.ok(features.codecs.includes("brotli"));
  });

  it("exposes reader and writer subpath entrypoints and Zod-style p namespaces", () => {
    assert.equal(readerMod.isReaderAvailable(), true);
    assert.equal(writerMod.isWriterAvailable(), true);

    // Root `p` exposes unified schema DSL + reader + writer with identical function identities.
    assert.strictEqual(p.schema, schema);
    assert.strictEqual(p.int64, int64);
    assert.strictEqual(p.string, strType);
    assert.strictEqual(p.string, utf8);
    assert.strictEqual(p.null, nullType);
    assert.strictEqual(p.readMetadataSync, rootMod.readMetadataSync);
    assert.strictEqual(p.writeParquetToBufferSync, rootMod.writeParquetToBufferSync);

    assert.equal("p" in p, false);
    assert.equal("t" in p, false);
    assert.equal("t" in rootMod, false);
    assert.equal("getStreamSink" in p, false);
    assert.equal("createStreamSink" in p, false);
    assert.equal("getStreamSink" in writerMod, false);

    // Every schema type constructor is exported identically across all entrypoints and `p`.
    for (const key of [
      "nullType",
      "null",
      "boolean",
      "int8",
      "int16",
      "int32",
      "int64",
      "uint8",
      "uint16",
      "uint32",
      "uint64",
      "float16",
      "float32",
      "float64",
      "utf8",
      "string",
      "largeUtf8",
      "binary",
      "largeBinary",
      "fixedBinary",
      "uuid",
      "date32",
      "date64",
      "time32",
      "time64",
      "timestamp",
      "duration",
      "interval",
      "decimal32",
      "decimal64",
      "decimal128",
      "decimal256",
      "list",
      "largeList",
      "fixedList",
      "struct",
      "map",
      "dict",
    ]) {
      const fn = rootMod[key];
      assert.equal(typeof fn, "function", `rootMod.${key}`);
      assert.strictEqual(p[key], fn, `p.${key}`);
      assert.strictEqual(readerMod[key], fn, `readerMod.${key}`);
      assert.strictEqual(readerMod.p[key], fn, `readerMod.p.${key}`);
      assert.strictEqual(writerMod[key], fn, `writerMod.${key}`);
      assert.strictEqual(writerMod.p[key], fn, `writerMod.p.${key}`);
    }

    // Subpath `p` namespaces stay strictly scoped and root `p` equals their exact union.
    assert.strictEqual(readerMod.p.openParquet, readerMod.openParquet);
    assert.equal("writeParquet" in readerMod.p, false);
    assert.equal("p" in readerMod.p, false);

    assert.strictEqual(writerMod.p.writeParquet, writerMod.writeParquet);
    assert.equal("openParquet" in writerMod.p, false);
    assert.equal("p" in writerMod.p, false);

    const pKeys = Object.keys(p).sort();
    const unionKeys = Array.from(
      new Set([...Object.keys(readerMod.p), ...Object.keys(writerMod.p)]),
    ).sort();
    const rootMinusP = Object.keys(rootMod)
      .filter((k) => k !== "p")
      .sort();

    assert.deepEqual(pKeys, unionKeys);
    assert.deepEqual(pKeys, rootMinusP);
  });

  it("maps native BridgeError codes to structured ParquetError instances", () => {
    assert.throws(
      () => readMetadataSync(new Uint8Array([1, 2, 3])),
      (err) => {
        assert.ok(err instanceof ParquetError);
        assert.equal(err.name, "ParquetError");
        assert.ok(err.code === "eof" || err.code === "invalid-input" || err.code === "general");
        return true;
      },
    );
  });

  it("normalizes all error codes, DOMException aborts/timeouts, and cross-realm objects", () => {
    const allCodes = [
      "invalid-input",
      "io",
      "eof",
      "unsupported-codec",
      "checksum-mismatch",
      "not-implemented",
      "allocation",
      "general",
      "aborted",
    ];

    for (const code of allCodes) {
      const mapped = toParquetError(new Error(`[par1:${code}] detail for ${code}`));
      assert.ok(mapped instanceof ParquetError);
      assert.equal(mapped.code, code);
      assert.equal(mapped.message, `detail for ${code}`);
    }

    // Empty message after valid tag preserves code.
    const emptyMsg = toParquetError(new Error("[par1:eof] "));
    assert.equal(emptyMsg.code, "eof");
    assert.equal(emptyMsg.message, "");

    // Unknown tag falls back to "general" with intact message.
    const unknownTag = toParquetError(new Error("[par1:bogus] raw message"));
    assert.equal(unknownTag.code, "general");
    assert.equal(unknownTag.message, "[par1:bogus] raw message");

    // AbortError, TimeoutError (AbortSignal.timeout), ABORT_ERR, and Cancelled -> "aborted".
    assert.equal(toParquetError(new DOMException("aborted", "AbortError")).code, "aborted");
    assert.equal(toParquetError(new DOMException("timed out", "TimeoutError")).code, "aborted");
    assert.equal(toParquetError({ name: "Error", message: "stopped", code: "ABORT_ERR" }).code, "aborted");
    assert.equal(toParquetError({ name: "Error", message: "cancelled", code: "Cancelled" }).code, "aborted");

    // Cross-realm error-like object preserves tagged code.
    const crossRealm = toParquetError({ name: "Error", message: "[par1:io] disk failure" });
    assert.equal(crossRealm.code, "io");
    assert.equal(crossRealm.message, "disk failure");

    // Existing ParquetError passes through unchanged; primitive throws wrap cleanly.
    const existing = new ParquetError("allocation", "oom");
    assert.strictEqual(toParquetError(existing), existing);

    const nonError = toParquetError("plain string failure");
    assert.equal(nonError.code, "general");
    assert.equal(nonError.message, "plain string failure");
  });

  it("keeps platform triple detection consistent and maintains an acyclic, decoupled dist import graph", () => {
    assert.equal(resolvePlatformTriple(), resolveScriptPlatformTriple());

    const pkgRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
    const pkgJson = JSON.parse(readFileSync(join(pkgRoot, "package.json"), "utf8"));
    const distDir = join(pkgRoot, "dist");
    const jsFiles = [];

    const walk = (dir) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(full);
        } else if (entry.name.endsWith(".js")) {
          jsFiles.push(full);
        }
      }
    };

    walk(distDir);
    assert.ok(jsFiles.length > 0);

    const resolveSubpathImport = (spec) => {
      const target = pkgJson.imports?.[spec];
      const rel = typeof target === "string" ? target : target?.default;
      assert.ok(typeof rel === "string", `Unmapped package import ${spec}`);
      return resolve(pkgRoot, rel);
    };

    const stripComments = (src) => src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    const specRe = /(?:import|export)\s+(?:[^"'`]*?\s+from\s+)?["']([.#][^"']+)["']/g;
    const graph = new Map();

    for (const file of jsFiles) {
      const src = stripComments(readFileSync(file, "utf8"));
      const deps = [];
      for (const match of src.matchAll(specRe)) {
        const spec = match[1];
        deps.push(spec.startsWith("#") ? resolveSubpathImport(spec) : resolve(dirname(file), spec));
      }
      graph.set(file, deps);
    }

    // Verify zero circular dependencies across the entire built JS module graph.
    const state = new Map(); // 1 = visiting, 2 = done
    const dfs = (node, stack) => {
      state.set(node, 1);
      for (const dep of graph.get(node) ?? []) {
        const st = state.get(dep) ?? 0;
        if (st === 1) {
          const cycle = [...stack.slice(stack.indexOf(dep)), dep].map((f) =>
            relative(distDir, f),
          );
          assert.fail(`Circular runtime import detected in dist/: ${cycle.join(" -> ")}`);
        }
        if (st === 0) {
          dfs(dep, [...stack, dep]);
        }
      }
      state.set(node, 2);
    };

    for (const file of jsFiles) {
      if ((state.get(file) ?? 0) === 0) {
        dfs(file, [file]);
      }
    }

    const collectClosure = (entry) => {
      const reach = new Set();
      const queue = [entry];

      while (queue.length > 0) {
        const cur = queue.pop();
        if (reach.has(cur)) continue;
        reach.add(cur);
        for (const dep of graph.get(cur) ?? []) {
          queue.push(dep);
        }
      }

      return [...reach].map((f) => relative(distDir, f).replaceAll("\\", "/"));
    };

    // Verify @par1/par1/writer runtime closure excludes reader/ and data/ modules.
    const writerEntry = resolve(pkgRoot, pkgJson.exports["./writer"].import);
    const writerRel = collectClosure(writerEntry);
    for (const mod of writerRel) {
      assert.equal(
        mod.startsWith("engine/reader/") || mod.startsWith("engine/data/"),
        false,
        `@par1/par1/writer runtime graph must not load reader/data module ${mod}`,
      );
    }

    // Symmetrically verify @par1/par1/reader runtime closure excludes writer/ modules.
    const readerEntry = resolve(pkgRoot, pkgJson.exports["./reader"].import);
    const readerRel = collectClosure(readerEntry);
    for (const mod of readerRel) {
      assert.equal(
        mod.startsWith("engine/writer/"),
        false,
        `@par1/par1/reader runtime graph must not load writer module ${mod}`,
      );
    }
  });
});
