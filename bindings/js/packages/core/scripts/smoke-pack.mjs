import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import {
  extractTgzStripFirst,
  packPackage,
  runCommand,
  writeConsumerTsconfig,
} from "../../../scripts/pack-utils.mjs";

const coreDir = dirname(dirname(fileURLToPath(import.meta.url)));
const require = createRequire(import.meta.url);
const typesDir = dirname(dirname(require.resolve("@types/node/package.json")));
const tscScript = require.resolve("typescript/bin/tsc");

const pkg = JSON.parse(readFileSync(join(coreDir, "package.json"), "utf8"));
assert.deepEqual(Object.keys(pkg.dependencies ?? {}), [], "@par1/core must have zero dependencies");
for (const [subpath, target] of Object.entries(pkg.exports ?? {})) {
  for (const field of ["import", "types"]) {
    assert.ok(existsSync(join(coreDir, target[field])), `Missing ${subpath}.${field}`);
  }
}

const workDir = mkdtempSync(join(tmpdir(), "par1-core-pack-smoke-"));
try {
  const packDir = join(workDir, "tarballs");
  const consumerDir = join(workDir, "consumer");
  const corePkgDir = join(consumerDir, "node_modules", "@par1", "core");

  mkdirSync(packDir, { recursive: true });
  mkdirSync(corePkgDir, { recursive: true });

  const tgzPath = join(packDir, "core.tgz");
  packPackage(coreDir, tgzPath);
  extractTgzStripFirst(tgzPath, corePkgDir);

  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-core-consumer-smoke", private: true, type: "module" }, null, 2),
  );

  // Verify standalone @par1/core usage (no native addon, no @par1/par1 installed).
  const consumerTs = `import assert from "node:assert/strict";
import {
  ParquetError,
  int64,
  isParquetError,
  schema,
  string,
  type AsyncReadSource,
  type AsyncWriteSink,
  type infer as InferRow,
  type input as WriteRow,
} from "@par1/core";

export const events = schema({
  id: int64(),
  city: string().nullable(),
});
export type EventRow = InferRow<typeof events>;
export type EventInput = WriteRow<typeof events>;

export function makeNoopSource(): AsyncReadSource {
  return {
    byteLength: 0,
    async readAt(_offset, length) {
      return new Uint8Array(length);
    },
  };
}

export function makeNoopSink(): AsyncWriteSink {
  return {
    write() {},
  };
}

const err = new ParquetError("eof", "unexpected eof");
assert.equal(isParquetError(err), true);
assert.equal(Object.isFrozen(events), true);
assert.equal(events.fields.length, 2);
console.log("core consumer pack smoke ok");
`;

  writeFileSync(join(consumerDir, "consumer.ts"), consumerTs);
  writeConsumerTsconfig(consumerDir, typesDir);

  runCommand(process.execPath, [tscScript, "-p", join(consumerDir, "tsconfig.json")], consumerDir);
  runCommand(process.execPath, [join(consumerDir, "out", "consumer.js")], consumerDir);
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
