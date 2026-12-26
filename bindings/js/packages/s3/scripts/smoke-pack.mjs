import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import {
  cleanNativeOverrideEnv,
  extractTgzStripFirst,
  linkPackageDir,
  packPackage,
  runCommand,
  stageNativeOptionalPackage,
  writeConsumerTsconfig,
} from "../../../scripts/pack-utils.mjs";
import { resolvePlatformTriple } from "../../../scripts/platform.mjs";

const s3Dir = dirname(dirname(fileURLToPath(import.meta.url)));
const coreDir = resolve(s3Dir, "..", "core");
const par1Dir = resolve(s3Dir, "..", "par1");
const require = createRequire(import.meta.url);
const typesDir = dirname(dirname(require.resolve("@types/node/package.json")));
const tscScript = require.resolve("typescript/bin/tsc");
const awsSdkDir = dirname(require.resolve("@aws-sdk/client-s3/package.json"));

// Verify manifest invariants for @par1/s3: depends only on @par1/core and peer-depends on AWS SDK.
const s3Pkg = JSON.parse(readFileSync(join(s3Dir, "package.json"), "utf8"));
const corePkg = JSON.parse(readFileSync(join(coreDir, "package.json"), "utf8"));
const par1Pkg = JSON.parse(readFileSync(join(par1Dir, "package.json"), "utf8"));
assert.deepEqual(
  Object.keys(s3Pkg.dependencies ?? {}),
  ["@par1/core"],
  "@par1/s3 must depend only on @par1/core",
);
assert.deepEqual(
  Object.keys(s3Pkg.peerDependencies ?? {}),
  ["@aws-sdk/client-s3"],
  "@par1/s3 peerDependencies must contain only @aws-sdk/client-s3 (no @par1/par1)",
);
assert.equal(s3Pkg.peerDependencies["@aws-sdk/client-s3"], "^3.0.0");
for (const [subpath, target] of Object.entries(s3Pkg.exports ?? {})) {
  for (const field of ["import", "types"]) {
    const abs = join(s3Dir, target[field]);
    assert.ok(existsSync(abs), `Exported file missing on disk for ${subpath}.${field}: ${abs}`);
  }
}

const triple = resolvePlatformTriple();
const binaryName = `par1.${triple}.node`;
const stagedBinary = join(par1Dir, binaryName);
assert.ok(existsSync(stagedBinary), `Missing staged native addon ${stagedBinary}`);

const workDir = mkdtempSync(join(tmpdir(), "par1-s3-pack-smoke-"));

try {
  const packDir = join(workDir, "tarballs");
  mkdirSync(packDir, { recursive: true });

  const coreTgz = join(packDir, "core.tgz");
  const par1Tgz = join(packDir, "par1.tgz");
  const s3Tgz = join(packDir, "s3.tgz");

  packPackage(coreDir, coreTgz);
  packPackage(par1Dir, par1Tgz);
  packPackage(s3Dir, s3Tgz);

  // ---------------------------------------------------------------------------
  // Consumer 1: @par1/s3 + @par1/core + @aws-sdk/client-s3 ONLY (NO @par1/par1,
  // NO native binary). Verifies zero coupling to the full engine package.
  // ---------------------------------------------------------------------------
  const standaloneDir = join(workDir, "standalone");
  const standaloneCoreDir = join(standaloneDir, "node_modules", "@par1", "core");
  const standaloneS3Dir = join(standaloneDir, "node_modules", "@par1", "s3");

  mkdirSync(standaloneCoreDir, { recursive: true });
  mkdirSync(standaloneS3Dir, { recursive: true });

  extractTgzStripFirst(coreTgz, standaloneCoreDir);
  extractTgzStripFirst(s3Tgz, standaloneS3Dir);
  linkPackageDir(awsSdkDir, join(standaloneDir, "node_modules", "@aws-sdk", "client-s3"));

  // Verify packed @par1/s3 package.json rewrote workspace:^ -> ^<coreVersion> and drops @par1/par1.
  const packedS3Pkg = JSON.parse(readFileSync(join(standaloneS3Dir, "package.json"), "utf8"));
  assert.equal(packedS3Pkg.dependencies?.["@par1/core"], `^${corePkg.version}`);
  assert.equal(packedS3Pkg.peerDependencies?.["@par1/par1"], undefined);

  writeFileSync(
    join(standaloneDir, "package.json"),
    JSON.stringify({ name: "par1-s3-standalone-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(standaloneDir, "consumer.ts"),
    `import assert from "node:assert/strict";
import { GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { ParquetError, isParquetError } from "@par1/core";
import { s3, type S3ClientLike } from "@par1/s3";

export const realClient: S3ClientLike = new S3Client({ region: "us-east-1" });
export const parsed = s3.parseUri("s3://bucket/path/file.parquet");
assert.deepEqual(parsed, { bucket: "bucket", key: "path/file.parquet" });

let payload = new Uint8Array(0);
const mockClient: S3ClientLike = {
  async send(cmd: unknown) {
    if (cmd instanceof PutObjectCommand) {
      payload = (cmd.input.Body as Uint8Array).slice();
      return { $metadata: { httpStatusCode: 200 }, ETag: '"e1"' };
    }
    if (cmd instanceof GetObjectCommand) {
      return {
        $metadata: { httpStatusCode: 206 },
        ContentRange: \`bytes 0-\${payload.byteLength - 1}/\${payload.byteLength}\`,
        ETag: '"e1"',
        Body: { async transformToByteArray() { return payload.slice(); } },
      };
    }
    throw new Error("unexpected");
  },
};

const sink = s3.createSink({ client: mockClient, uri: "s3://bucket/path/file.parquet" });
await sink.write(new Uint8Array([1, 2, 3, 4]));
await sink.close!();
assert.equal(sink.result?.etag, '"e1"');

const source = s3.createSource({ client: mockClient, uri: "s3://bucket/path/file.parquet" });
const read = await source.readAt(0, 4);
assert.deepEqual(Array.from(read), [1, 2, 3, 4]);

assert.throws(
  () => s3.parseUri("https://not-s3/x"),
  (err) => err instanceof ParquetError && isParquetError(err) && err.code === "invalid-input",
);
console.log("s3 standalone (no @par1/par1) pack smoke ok");
`,
  );

  writeConsumerTsconfig(standaloneDir, typesDir);
  runCommand(
    process.execPath,
    [tscScript, "-p", join(standaloneDir, "tsconfig.json")],
    standaloneDir,
  );
  runCommand(process.execPath, [join(standaloneDir, "out", "consumer.js")], standaloneDir);

  // ---------------------------------------------------------------------------
  // Consumer 2: Full round-trip with @par1/core + @par1/par1 + @par1/s3.
  // ---------------------------------------------------------------------------
  const consumerDir = join(workDir, "consumer");
  const par1ScopeDir = join(consumerDir, "node_modules", "@par1");
  const corePkgDir = join(par1ScopeDir, "core");
  const par1PkgDir = join(par1ScopeDir, "par1");
  const s3PkgDir = join(par1ScopeDir, "s3");

  mkdirSync(corePkgDir, { recursive: true });
  mkdirSync(par1PkgDir, { recursive: true });
  mkdirSync(s3PkgDir, { recursive: true });

  extractTgzStripFirst(coreTgz, corePkgDir);
  extractTgzStripFirst(par1Tgz, par1PkgDir);
  extractTgzStripFirst(s3Tgz, s3PkgDir);

  stageNativeOptionalPackage({
    scopeDir: par1ScopeDir,
    pkgShortName: "par1",
    triple,
    version: par1Pkg.version,
    binaryPrefix: "par1",
    stagedBinaryPath: stagedBinary,
  });

  linkPackageDir(awsSdkDir, join(consumerDir, "node_modules", "@aws-sdk", "client-s3"));

  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-s3-consumer-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(consumerDir, "consumer.ts"),
    `import assert from "node:assert/strict";
import { GetObjectCommand, PutObjectCommand, S3Client } from "@aws-sdk/client-s3";
import { p } from "@par1/par1";
import { s3, type S3ClientLike, type S3WriteSink } from "@par1/s3";

export const realClient: S3ClientLike = new S3Client({ region: "us-east-1" });
export const parsed = s3.parseUri("s3://smoke-bucket/events.parquet");

const events = p.schema({ id: p.int64(), city: p.string() });
let stored = new Uint8Array(0);

const mockClient: S3ClientLike = {
  async send(command: unknown) {
    if (command instanceof PutObjectCommand) {
      stored = (command.input.Body as Uint8Array).slice();
      return { $metadata: { httpStatusCode: 200 }, ETag: '"smoke-etag"', VersionId: "v1" };
    }
    if (command instanceof GetObjectCommand) {
      const range = command.input.Range ?? "";
      const suffix = /^bytes=-(\\d+)$/.exec(range);
      if (suffix) {
        const start = Math.max(0, stored.byteLength - Number(suffix[1]));
        const slice = stored.subarray(start);
        return {
          $metadata: { httpStatusCode: 206 },
          ContentRange: \`bytes \${start}-\${stored.byteLength - 1}/\${stored.byteLength}\`,
          ETag: '"smoke-etag"',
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
          ETag: '"smoke-etag"',
          Body: { async transformToByteArray() { return slice.slice(); } },
        };
      }
    }
    throw new Error("Unexpected command");
  },
};

export const sink: S3WriteSink = s3.createSink({
  client: mockClient,
  uri: "s3://smoke-bucket/events.parquet",
  contentType: "application/vnd.apache.parquet",
});

const writeRes = await p.writeParquet(sink, events, [
  { id: 1n, city: "Seoul" },
  { id: 2n, city: "Busan" },
]);
assert.equal(writeRes.numRows, 2);
assert.equal(sink.result?.etag, '"smoke-etag"');

const source = s3.createSource({
  client: mockClient,
  bucket: parsed.bucket,
  key: parsed.key,
});
const rows: p.infer<typeof events>[] = await p.readParquetRows(source, {
  requestedSchema: events,
});
assert.deepEqual(rows, [
  { id: 1n, city: "Seoul" },
  { id: 2n, city: "Busan" },
]);
console.log("s3 consumer pack smoke ok");
`,
  );

  writeConsumerTsconfig(consumerDir, typesDir);

  runCommand(process.execPath, [tscScript, "-p", join(consumerDir, "tsconfig.json")], consumerDir);
  runCommand(process.execPath, [join(consumerDir, "out", "consumer.js")], consumerDir, {
    env: cleanNativeOverrideEnv(),
  });
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
