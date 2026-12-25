import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { compiledFeatures, p, schema, version } from "@par1/par1";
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
    assert.strictEqual(p.schema, schema);
    assert.equal(resolvePlatformTriple(), resolveScriptPlatformTriple());
  });
});
