import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import {
  cleanNativeOverrideEnv,
  extractTgzStripFirst,
  linkPackageDir,
  packPackage,
  runCommand,
  stageNativeOptionalPackage,
} from "./pack-utils.mjs";
import { resolvePlatformTriple } from "./platform.mjs";

const jsRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const packagesDir = join(jsRoot, "packages");
const coreDir = join(packagesDir, "core");
const par1Dir = join(packagesDir, "par1");
const readerDir = join(packagesDir, "reader");
const writerDir = join(packagesDir, "writer");
const s3Dir = join(packagesDir, "s3");

const require = createRequire(join(s3Dir, "package.json"));
const awsSdkDir = dirname(require.resolve("@aws-sdk/client-s3/package.json"));
const nodeTypesDir = dirname(require.resolve("@types/node/package.json"));
const triple = resolvePlatformTriple();

const par1Pkg = JSON.parse(readFileSync(join(par1Dir, "package.json"), "utf8"));
const readerPkg = JSON.parse(readFileSync(join(readerDir, "package.json"), "utf8"));
const writerPkg = JSON.parse(readFileSync(join(writerDir, "package.json"), "utf8"));

const par1Binary = join(par1Dir, `par1.${triple}.node`);
const readerBinary = join(readerDir, `par1-reader.${triple}.node`);
const writerBinary = join(writerDir, `par1-writer.${triple}.node`);
for (const bin of [par1Binary, readerBinary, writerBinary]) {
  assert.ok(existsSync(bin), `Missing staged native addon ${bin}; run build:native first`);
}

const denoCmd = process.platform === "win32" ? "deno.exe" : "deno";
const workDir = mkdtempSync(join(tmpdir(), "par1-deno-pack-smoke-"));

try {
  const packDir = join(workDir, "tarballs");
  const consumerDir = join(workDir, "consumer");
  const scopeDir = join(consumerDir, "node_modules", "@par1");
  mkdirSync(packDir, { recursive: true });

  for (const [sub, dir] of [
    ["core", coreDir],
    ["par1", par1Dir],
    ["reader", readerDir],
    ["writer", writerDir],
    ["s3", s3Dir],
  ]) {
    const tgz = join(packDir, `${sub}.tgz`);
    packPackage(dir, tgz);
    const dest = join(scopeDir, sub);
    mkdirSync(dest, { recursive: true });
    extractTgzStripFirst(tgz, dest);
  }

  stageNativeOptionalPackage({
    scopeDir,
    pkgShortName: "par1",
    triple,
    version: par1Pkg.version,
    binaryPrefix: "par1",
    stagedBinaryPath: par1Binary,
  });
  stageNativeOptionalPackage({
    scopeDir,
    pkgShortName: "reader",
    triple,
    version: readerPkg.version,
    binaryPrefix: "par1-reader",
    stagedBinaryPath: readerBinary,
  });
  stageNativeOptionalPackage({
    scopeDir,
    pkgShortName: "writer",
    triple,
    version: writerPkg.version,
    binaryPrefix: "par1-writer",
    stagedBinaryPath: writerBinary,
  });

  // 1. Verify @par1/par1, @par1/reader, and @par1/writer type-check in pure Deno
  //    without @types/node or any external packages installed.
  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-deno-consumer-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(consumerDir, "pure.ts"),
    `import { p } from "@par1/par1";
import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";

const events = p.schema({ id: p.int64(), city: p.string().nullable() });
const bytes = pw.writeParquetToBufferSync(events, [{ id: 1n, city: "Seoul" }]);
const blob = new Blob([bytes.subarray(0)]);
export const rowsPromise: Promise<p.infer<typeof events>[]> = pr.readParquetRows(blob, {
  requestedSchema: events,
});
`,
  );

  const denoEnv = {
    ...cleanNativeOverrideEnv(),
    DENO_DIR: join(workDir, ".deno"),
  };

  runCommand(denoCmd, ["check", "pure.ts"], consumerDir, { env: denoEnv });

  // 2. Link @aws-sdk/client-s3 and @types/node and run full end-to-end check + runtime smoke.
  linkPackageDir(awsSdkDir, join(consumerDir, "node_modules", "@aws-sdk", "client-s3"));
  linkPackageDir(nodeTypesDir, join(consumerDir, "node_modules", "@types", "node"));

  writeFileSync(
    join(consumerDir, "main.ts"),
    `import assert from "node:assert/strict";
import { GetObjectCommand, PutObjectCommand } from "@aws-sdk/client-s3";
import { p } from "@par1/par1";
import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";
import { s3, type S3ClientLike } from "@par1/s3";

const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
});

const inputRows: p.input<typeof events>[] = [
  { id: 1n, city: "Seoul", ts: new Date("2025-01-01T00:00:00Z") },
  { id: 2n, city: null, ts: new Date("2025-01-02T00:00:00Z") },
];

// Full @par1/par1 roundtrip + DOM Blob compatibility.
const fullBytes = p.writeParquetToBufferSync(events, inputRows, { compression: "zstd" });
const fullRows: p.infer<typeof events>[] = await p.readParquetRows(
  new Blob([fullBytes.subarray(0)]),
  { requestedSchema: events, filter: p.col("id").ge(1n) },
);
assert.equal(fullRows.length, 2);
assert.equal(fullRows[0]!.city, "Seoul");
assert.equal(fullRows[1]!.city, null);

// Split @par1/writer -> @par1/reader interop in the same Deno process.
assert.equal(pr.compiledFeatures().reader, true);
assert.equal(pr.compiledFeatures().writer, false);
assert.equal(pw.compiledFeatures().reader, false);
assert.equal(pw.compiledFeatures().writer, true);

const splitBytes = await pw.writeParquetToBuffer(events, inputRows);
const batches = await pr.readParquet(splitBytes, { requestedSchema: events, batchSize: 1 });
const rewritten = await pw.writeParquetToBuffer(events, batches);
assert.equal(pr.readMetadataSync(rewritten).numRows, 2);

// @par1/s3 upload + suffix/range read roundtrip.
let stored = new Uint8Array(0);
const mockClient: S3ClientLike = {
  async send(cmd: unknown) {
    if (cmd instanceof PutObjectCommand) {
      stored = (cmd.input.Body as Uint8Array).slice();
      return { $metadata: { httpStatusCode: 200 }, ETag: '"deno-1"' };
    }
    if (cmd instanceof GetObjectCommand) {
      const range = cmd.input.Range ?? "";
      const suffix = /^bytes=-(\\d+)$/.exec(range);
      if (suffix) {
        const start = Math.max(0, stored.byteLength - Number(suffix[1]));
        const slice = stored.subarray(start);
        return {
          $metadata: { httpStatusCode: 206 },
          ContentRange: \`bytes \${start}-\${stored.byteLength - 1}/\${stored.byteLength}\`,
          ETag: '"deno-1"',
          Body: { async transformToByteArray() { return slice.slice(); } },
        };
      }
      const bounded = /^bytes=(\\d+)-(\\d+)$/.exec(range);
      if (bounded) {
        const s = Number(bounded[1]);
        const e = Number(bounded[2]);
        const slice = stored.subarray(s, e + 1);
        return {
          $metadata: { httpStatusCode: 206 },
          ContentRange: \`bytes \${s}-\${e}/\${stored.byteLength}\`,
          ETag: '"deno-1"',
          Body: { async transformToByteArray() { return slice.slice(); } },
        };
      }
    }
    throw new Error("unexpected S3 command");
  },
};

const sink = s3.createSink({ client: mockClient, uri: "s3://deno-bucket/events.parquet" });
const writeRes = await pw.writeParquet(sink, events, inputRows);
assert.equal(writeRes.numRows, 2);
assert.equal(sink.result?.etag, '"deno-1"');

const source = s3.createSource({ client: mockClient, uri: "s3://deno-bucket/events.parquet" });
const s3Rows = await pr.readParquetRows(source, { requestedSchema: events });
assert.equal(s3Rows.length, 2);
assert.equal(s3Rows[0]!.id, 1n);
console.log("deno packed consumer smoke ok");
`,
  );

  runCommand(denoCmd, ["check", "main.ts"], consumerDir, { env: denoEnv });
  runCommand(
    denoCmd,
    ["run", "--allow-read", "--allow-env", "--allow-ffi", "main.ts"],
    consumerDir,
    { env: denoEnv },
  );
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
