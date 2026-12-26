import assert from "node:assert/strict";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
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
  writeDefaultConsumerTsconfig,
} from "../../../scripts/pack-utils.mjs";
import { resolvePlatformTriple } from "../../../scripts/platform.mjs";

const readerDir = dirname(dirname(fileURLToPath(import.meta.url)));
const coreDir = resolve(readerDir, "..", "core");
const s3Dir = resolve(readerDir, "..", "s3");
const samplePath = resolve(readerDir, "..", "par1", "test", "fixtures", "sample.parquet");
const require = createRequire(import.meta.url);
const typesDir = dirname(dirname(require.resolve("@types/node/package.json")));
const tscScript = require.resolve("typescript/bin/tsc");
const awsSdkDir = dirname(require.resolve("@aws-sdk/client-s3/package.json"));

const triple = resolvePlatformTriple();
const binaryName = `par1-reader.${triple}.node`;
const stagedBinary = join(readerDir, binaryName);
assert.ok(
  existsSync(stagedBinary),
  `Missing staged native addon ${stagedBinary}; run @par1/reader build:native first`,
);

const readerPkg = JSON.parse(readFileSync(join(readerDir, "package.json"), "utf8"));
const rootImport = join(readerDir, readerPkg.exports["."].import);
assert.ok(
  existsSync(rootImport),
  `Missing compiled TypeScript output at ${rootImport}; run build:ts first`,
);

const workDir = mkdtempSync(join(tmpdir(), "par1-reader-pack-smoke-"));

try {
  const packDir = join(workDir, "tarballs");
  const consumerDir = join(workDir, "consumer");
  const scopeDir = join(consumerDir, "node_modules", "@par1");
  const corePkgDir = join(scopeDir, "core");
  const readerPkgDir = join(scopeDir, "reader");
  const s3PkgDir = join(scopeDir, "s3");

  mkdirSync(packDir, { recursive: true });
  mkdirSync(corePkgDir, { recursive: true });
  mkdirSync(readerPkgDir, { recursive: true });
  mkdirSync(s3PkgDir, { recursive: true });

  const coreTgz = join(packDir, "core.tgz");
  const readerTgz = join(packDir, "reader.tgz");
  const s3Tgz = join(packDir, "s3.tgz");

  packPackage(coreDir, coreTgz);
  packPackage(readerDir, readerTgz);
  packPackage(s3Dir, s3Tgz);

  extractTgzStripFirst(coreTgz, corePkgDir);
  extractTgzStripFirst(readerTgz, readerPkgDir);
  extractTgzStripFirst(s3Tgz, s3PkgDir);

  assert.equal(
    existsSync(join(readerPkgDir, binaryName)),
    false,
    "Packed @par1/reader tarball must not bundle platform .node binaries",
  );

  // Confirm packed @par1/reader tarball omits all writer files.
  const walkFiles = (dir) => {
    const out = [];
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) out.push(...walkFiles(full));
      else out.push(relative(readerPkgDir, full).replaceAll("\\", "/"));
    }
    return out;
  };

  for (const rel of walkFiles(readerPkgDir)) {
    assert.equal(
      rel.includes("engine/writer/") || rel.includes("writer-types"),
      false,
      `Packed @par1/reader tarball must not include writer artifact ${rel}`,
    );
  }

  stageNativeOptionalPackage({
    scopeDir,
    pkgShortName: "reader",
    triple,
    version: readerPkg.version,
    binaryPrefix: "par1-reader",
    stagedBinaryPath: stagedBinary,
  });

  linkPackageDir(awsSdkDir, join(consumerDir, "node_modules", "@aws-sdk", "client-s3"));

  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-reader-consumer-smoke", private: true, type: "module" }, null, 2),
  );

  const consumerTs = `import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { GetObjectCommand } from "@aws-sdk/client-s3";
import { ParquetError, isParquetError } from "@par1/core";
import {
  compiledFeatures,
  isReaderAvailable,
  openParquet,
  p,
  readMetadataSync,
  readParquetRows,
  // @ts-expect-error writer-only AsyncWriteSink must not appear in packed @par1/reader .d.ts
  type AsyncWriteSink as _NoWriteSink,
  // @ts-expect-error writer-only StatisticsLevel must not appear in packed @par1/reader .d.ts
  type StatisticsLevel as _NoStats,
  type AsyncReadSource,
  type ScanMetrics,
} from "@par1/reader";
import { s3, type S3ClientLike } from "@par1/s3";

// @ts-expect-error @par1/reader namespace excludes writeParquet in packed .d.ts
const _noWrite = p.writeParquet;
void _noWrite;

export function inspectSource(s: AsyncReadSource): AsyncReadSource {
  return s;
}
export type MetricsAlias = ScanMetrics;

const features = compiledFeatures();
assert.equal(isReaderAvailable(), true);
assert.equal(features.reader, true);
assert.equal(features.writer, false);

const sampleBytes = new Uint8Array(readFileSync(${JSON.stringify(samplePath)}));
assert.equal(readMetadataSync(sampleBytes).numRows, 40);

const mockClient: S3ClientLike = {
  async send(cmd: unknown) {
    if (cmd instanceof GetObjectCommand) {
      const range = cmd.input.Range ?? "";
      const suffix = /^bytes=-(\\d+)$/.exec(range);
      if (suffix) {
        const start = Math.max(0, sampleBytes.byteLength - Number(suffix[1]));
        const slice = sampleBytes.subarray(start);
        return {
          $metadata: { httpStatusCode: 206 },
          ContentRange: \`bytes \${start}-\${sampleBytes.byteLength - 1}/\${sampleBytes.byteLength}\`,
          ETag: '"r1"',
          Body: { async transformToByteArray() { return slice.slice(); } },
        };
      }
      const bounded = /^bytes=(\\d+)-(\\d+)$/.exec(range);
      if (bounded) {
        const s = Number(bounded[1]);
        const e = Number(bounded[2]);
        const slice = sampleBytes.subarray(s, e + 1);
        return {
          $metadata: { httpStatusCode: 206 },
          ContentRange: \`bytes \${s}-\${e}/\${sampleBytes.byteLength}\`,
          ETag: '"r1"',
          Body: { async transformToByteArray() { return slice.slice(); } },
        };
      }
    }
    throw Object.assign(new Error("AccessDenied"), {
      name: "AccessDenied",
      $metadata: { httpStatusCode: 403 },
    });
  },
};

const source = s3.createSource({
  client: mockClient,
  uri: "s3://reader-only-bucket/sample.parquet",
});
const rows = await readParquetRows(source);
assert.equal(rows.length, 40);

const ac = new AbortController();
ac.abort(new Error("stop"));
await assert.rejects(
  () => openParquet(source, { signal: ac.signal }),
  (err) => err instanceof ParquetError && isParquetError(err) && err.code === "aborted",
);
console.log("reader consumer pack smoke ok");
`;

  writeFileSync(join(consumerDir, "consumer.ts"), consumerTs);
  writeConsumerTsconfig(consumerDir, typesDir);

  runCommand(process.execPath, [tscScript, "-p", join(consumerDir, "tsconfig.json")], consumerDir);

  // Verify default strict consumer settings (exactOptionalPropertyTypes: false, skipLibCheck: false).
  const defaultCheckTs = `import { p, type FilterObject } from "@par1/reader";

const okFilter: FilterObject = { id: 1, $or: [{ id: 2 }] };
// @ts-expect-error undefined column filter must fail even with exactOptionalPropertyTypes: false
const badCol: FilterObject = { id: undefined };
// @ts-expect-error unknown operator key must fail under default TS settings too
const badOpKey: FilterObject = { id: { $gteee: 2 } };
// @ts-expect-error FilterExpr on column must fail under default TS settings too
const badColExpr: FilterObject = { id: p.col("id").eq(1) };
// @ts-expect-error invalid $or scalar must fail under default TS settings too
const badOrScalar: FilterObject = { $or: true };
// @ts-expect-error invalid mixed $or scalar must fail under default TS settings too
const badMixedOr: FilterObject = { id: 1, $or: 3 };
void [p, okFilter, badCol, badOpKey, badColExpr, badOrScalar, badMixedOr];
`;

  writeFileSync(join(consumerDir, "default-check.ts"), defaultCheckTs);
  const defaultTsconfig = writeDefaultConsumerTsconfig(consumerDir, typesDir, "default-check.ts");
  runCommand(process.execPath, [tscScript, "-p", defaultTsconfig], consumerDir);

  runCommand(process.execPath, [join(consumerDir, "out", "consumer.js")], consumerDir, {
    env: cleanNativeOverrideEnv(),
  });
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
