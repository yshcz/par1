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
} from "../../../scripts/pack-utils.mjs";
import { resolvePlatformTriple } from "../../../scripts/platform.mjs";

const writerDir = dirname(dirname(fileURLToPath(import.meta.url)));
const coreDir = resolve(writerDir, "..", "core");
const readerDir = resolve(writerDir, "..", "reader");
const s3Dir = resolve(writerDir, "..", "s3");
const require = createRequire(import.meta.url);
const typesDir = dirname(dirname(require.resolve("@types/node/package.json")));
const tscScript = require.resolve("typescript/bin/tsc");
const awsSdkDir = dirname(require.resolve("@aws-sdk/client-s3/package.json"));

const triple = resolvePlatformTriple();
const writerBinaryName = `par1-writer.${triple}.node`;
const writerStagedBinary = join(writerDir, writerBinaryName);
assert.ok(
  existsSync(writerStagedBinary),
  `Missing staged native addon ${writerStagedBinary}; run @par1/writer build:native first`,
);

const readerBinaryName = `par1-reader.${triple}.node`;
const readerStagedBinary = join(readerDir, readerBinaryName);
assert.ok(
  existsSync(readerStagedBinary),
  `Missing staged native addon ${readerStagedBinary}; run @par1/reader build:native first`,
);

const writerPkg = JSON.parse(readFileSync(join(writerDir, "package.json"), "utf8"));
const readerPkg = JSON.parse(readFileSync(join(readerDir, "package.json"), "utf8"));
const rootImport = join(writerDir, writerPkg.exports["."].import);
assert.ok(
  existsSync(rootImport),
  `Missing compiled TypeScript output at ${rootImport}; run build:ts first`,
);

const workDir = mkdtempSync(join(tmpdir(), "par1-writer-pack-smoke-"));

try {
  const packDir = join(workDir, "tarballs");
  mkdirSync(packDir, { recursive: true });

  const coreTgz = join(packDir, "core.tgz");
  const writerTgz = join(packDir, "writer.tgz");
  const readerTgz = join(packDir, "reader.tgz");
  const s3Tgz = join(packDir, "s3.tgz");

  packPackage(coreDir, coreTgz);
  packPackage(writerDir, writerTgz);
  packPackage(readerDir, readerTgz);
  packPackage(s3Dir, s3Tgz);

  // ---------------------------------------------------------------------------
  // Consumer 1: @par1/writer + @par1/writer-<triple> + @par1/core + @par1/s3
  // ONLY (NO @par1/par1, NO @par1/reader, NO reader binary).
  // ---------------------------------------------------------------------------
  const standaloneDir = join(workDir, "standalone");
  const standaloneScope = join(standaloneDir, "node_modules", "@par1");
  const standaloneCoreDir = join(standaloneScope, "core");
  const standaloneWriterDir = join(standaloneScope, "writer");
  const standaloneS3Dir = join(standaloneScope, "s3");

  mkdirSync(standaloneCoreDir, { recursive: true });
  mkdirSync(standaloneWriterDir, { recursive: true });
  mkdirSync(standaloneS3Dir, { recursive: true });

  extractTgzStripFirst(coreTgz, standaloneCoreDir);
  extractTgzStripFirst(writerTgz, standaloneWriterDir);
  extractTgzStripFirst(s3Tgz, standaloneS3Dir);

  assert.equal(
    existsSync(join(standaloneWriterDir, writerBinaryName)),
    false,
    "Packed @par1/writer tarball must not bundle platform .node binaries",
  );

  // Confirm packed @par1/writer tarball omits all reader and data/batch files.
  const walkFiles = (dir) => {
    const out = [];
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) out.push(...walkFiles(full));
      else out.push(relative(standaloneWriterDir, full).replaceAll("\\", "/"));
    }
    return out;
  };

  for (const rel of walkFiles(standaloneWriterDir)) {
    assert.equal(
      rel.includes("engine/reader/") ||
        rel.includes("engine/data/") ||
        rel.includes("reader-types"),
      false,
      `Packed @par1/writer tarball must not include reader/data artifact ${rel}`,
    );
  }

  stageNativeOptionalPackage({
    scopeDir: standaloneScope,
    pkgShortName: "writer",
    triple,
    version: writerPkg.version,
    binaryPrefix: "par1-writer",
    stagedBinaryPath: writerStagedBinary,
  });

  linkPackageDir(awsSdkDir, join(standaloneDir, "node_modules", "@aws-sdk", "client-s3"));

  writeFileSync(
    join(standaloneDir, "package.json"),
    JSON.stringify({ name: "par1-writer-standalone-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(standaloneDir, "consumer.ts"),
    `import assert from "node:assert/strict";
import { PutObjectCommand } from "@aws-sdk/client-s3";
import { ParquetError, isParquetError } from "@par1/core";
import { s3, type S3ClientLike } from "@par1/s3";
import {
  compiledFeatures,
  isWriterAvailable,
  p,
  writeParquet,
  // @ts-expect-error reader-only AsyncReadSource must not appear in packed @par1/writer .d.ts
  type AsyncReadSource as _NoReadSource,
  // @ts-expect-error reader-only SizedReadSource must not appear in packed @par1/writer .d.ts
  type SizedReadSource as _NoSizedReadSource,
  // @ts-expect-error reader-only SuffixReadSource must not appear in packed @par1/writer .d.ts
  type SuffixReadSource as _NoSuffixReadSource,
  // @ts-expect-error reader-only ScanMetrics must not appear in packed @par1/writer .d.ts
  type ScanMetrics as _NoScanMetrics,
  type AsyncWriteSink,
  type CompressionCodec,
} from "@par1/writer";

// @ts-expect-error @par1/writer namespace excludes openParquet in packed .d.ts
const _noOpen = p.openParquet;
void _noOpen;

export function inspectSink(s: AsyncWriteSink): AsyncWriteSink {
  return s;
}
export type CodecAlias = CompressionCodec;

const features = compiledFeatures();
assert.equal(isWriterAvailable(), true);
assert.equal(features.reader, false);
assert.equal(features.writer, true);

const events = p.schema({ id: p.int64(), city: p.string().nullable() });
let uploaded = new Uint8Array(0);
const mockClient: S3ClientLike = {
  async send(cmd: unknown) {
    if (cmd instanceof PutObjectCommand) {
      uploaded = (cmd.input.Body as Uint8Array).slice();
      return { $metadata: { httpStatusCode: 200 }, ETag: '"w1"' };
    }
    throw new Error("unexpected");
  },
};

const sink = s3.createSink({ client: mockClient, uri: "s3://writer-only-bucket/events.parquet" });
const res = await writeParquet(
  sink,
  events,
  [
    { id: 1n, city: "Seoul" },
    { id: 2n, city: null },
  ],
  { compression: "zstd" },
);
assert.equal(res.numRows, 2);
assert.equal(sink.result?.etag, '"w1"');
assert.equal(new TextDecoder().decode(uploaded.subarray(0, 4)), "PAR1");

const failingClient: S3ClientLike = {
  async send() {
    throw Object.assign(new Error("AccessDenied"), {
      name: "AccessDenied",
      $metadata: { httpStatusCode: 403 },
    });
  },
};
const failSink = s3.createSink({ client: failingClient, uri: "s3://writer-only-bucket/fail.parquet" });
await assert.rejects(
  () => writeParquet(failSink, events, [{ id: 1n, city: "Seoul" }]),
  (err) => err instanceof ParquetError && isParquetError(err) && err.code === "io",
);
console.log("writer standalone consumer pack smoke ok");
`,
  );

  writeConsumerTsconfig(standaloneDir, typesDir);
  runCommand(
    process.execPath,
    [tscScript, "-p", join(standaloneDir, "tsconfig.json")],
    standaloneDir,
  );
  runCommand(process.execPath, [join(standaloneDir, "out", "consumer.js")], standaloneDir, {
    env: cleanNativeOverrideEnv(),
  });

  // ---------------------------------------------------------------------------
  // Consumer 2: Same-process @par1/reader + @par1/writer cross-package interop
  // using BOTH distinct optional platform packages (NO @par1/par1).
  // ---------------------------------------------------------------------------
  const interopDir = join(workDir, "interop");
  const interopScope = join(interopDir, "node_modules", "@par1");
  const interopCoreDir = join(interopScope, "core");
  const interopReaderDir = join(interopScope, "reader");
  const interopWriterDir = join(interopScope, "writer");

  mkdirSync(interopCoreDir, { recursive: true });
  mkdirSync(interopReaderDir, { recursive: true });
  mkdirSync(interopWriterDir, { recursive: true });

  extractTgzStripFirst(coreTgz, interopCoreDir);
  extractTgzStripFirst(readerTgz, interopReaderDir);
  extractTgzStripFirst(writerTgz, interopWriterDir);

  stageNativeOptionalPackage({
    scopeDir: interopScope,
    pkgShortName: "reader",
    triple,
    version: readerPkg.version,
    binaryPrefix: "par1-reader",
    stagedBinaryPath: readerStagedBinary,
  });

  stageNativeOptionalPackage({
    scopeDir: interopScope,
    pkgShortName: "writer",
    triple,
    version: writerPkg.version,
    binaryPrefix: "par1-writer",
    stagedBinaryPath: writerStagedBinary,
  });

  writeFileSync(
    join(interopDir, "package.json"),
    JSON.stringify({ name: "par1-split-interop-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(interopDir, "consumer.ts"),
    `import assert from "node:assert/strict";
import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";

assert.equal(pr.compiledFeatures().reader, true);
assert.equal(pr.compiledFeatures().writer, false);
assert.equal(pw.compiledFeatures().reader, false);
assert.equal(pw.compiledFeatures().writer, true);

export const events = pr.schema({
  id: pr.int64(),
  city: pr.string().nullable(),
  ts: pr.timestamp("microsecond", "UTC"),
});

export type EventInput = pw.input<typeof events>;
export type EventOutput = pr.infer<typeof events>;

const initialRows: EventInput[] = [
  { id: 1n, city: "Seoul", ts: new Date("2025-01-01T00:00:00Z") },
  { id: 2n, city: null, ts: new Date("2025-01-02T00:00:00Z") },
  { id: 3n, city: "Busan", ts: new Date("2025-01-03T00:00:00Z") },
];

const buf = pw.writeParquetToBufferSync(events, initialRows, { compression: "zstd" });
const batches = await pr.readParquet(buf, { requestedSchema: events, batchSize: 2 });
assert.equal(batches.length, 2);

const fromBatches = await pw.writeParquetToBuffer(events, batches);
const outRows: EventOutput[] = await pr.readParquetRows(fromBatches, { requestedSchema: events });
assert.equal(outRows.length, 3);
assert.equal(outRows[0]!.id, 1n);
assert.equal(outRows[1]!.city, null);
assert.equal(outRows[2]!.city, "Busan");

const fromSlice = await pw.writeParquetToBuffer(events, batches[0]!.slice(1, 1));
assert.equal(pr.readMetadataSync(fromSlice).numRows, 1);

await using asyncFile = await pr.openParquet(buf, { requestedSchema: events });
const fromAsyncScan = await pw.writeParquetToBuffer(asyncFile.schema, asyncFile.scan({ batchSize: 1 }));
assert.equal(pr.readMetadataSync(fromAsyncScan).numRows, 3);

using syncFile = pr.openParquetSync(buf, { requestedSchema: events });
const fromSyncScan = pw.writeParquetToBufferSync(syncFile.schema, syncFile.scan({ batchSize: 1 }));
assert.equal(pr.readMetadataSync(fromSyncScan).numRows, 3);

console.log("split reader+writer interop pack smoke ok");
`,
  );

  writeConsumerTsconfig(interopDir, typesDir);
  runCommand(process.execPath, [tscScript, "-p", join(interopDir, "tsconfig.json")], interopDir);
  runCommand(process.execPath, [join(interopDir, "out", "consumer.js")], interopDir, {
    env: cleanNativeOverrideEnv(),
  });

  // ---------------------------------------------------------------------------
  // Consumer 3: Cross-patch-version @par1/core (0.2.0 under @par1/reader and
  // 0.2.1 under @par1/writer) so TypeScript's (name, version) deduplicator
  // cannot unify the two copies. Verifies structural TypedSchema/ColumnBatch
  // compatibility, non-fallback InferWriteRow checking, and runtime interop.
  // ---------------------------------------------------------------------------
  const crossCoreDir = join(workDir, "cross-core");
  const crossScope = join(crossCoreDir, "node_modules", "@par1");
  const crossReaderDir = join(crossScope, "reader");
  const crossWriterDir = join(crossScope, "writer");
  const readerCoreDir = join(crossReaderDir, "node_modules", "@par1", "core");
  const writerCoreDir = join(crossWriterDir, "node_modules", "@par1", "core");

  mkdirSync(readerCoreDir, { recursive: true });
  mkdirSync(writerCoreDir, { recursive: true });

  extractTgzStripFirst(readerTgz, crossReaderDir);
  extractTgzStripFirst(writerTgz, crossWriterDir);
  extractTgzStripFirst(coreTgz, readerCoreDir);
  extractTgzStripFirst(coreTgz, writerCoreDir);

  // Bump the writer's nested @par1/core copy to a distinct patch version (0.2.1).
  const writerCorePkgPath = join(writerCoreDir, "package.json");
  const writerCorePkg = JSON.parse(readFileSync(writerCorePkgPath, "utf8"));
  const [maj, min, pat] = writerCorePkg.version.split(".").map(Number);
  writerCorePkg.version = `${maj}.${min}.${pat + 1}`;
  writeFileSync(writerCorePkgPath, JSON.stringify(writerCorePkg, null, 2));

  stageNativeOptionalPackage({
    scopeDir: crossScope,
    pkgShortName: "reader",
    triple,
    version: readerPkg.version,
    binaryPrefix: "par1-reader",
    stagedBinaryPath: readerStagedBinary,
  });

  stageNativeOptionalPackage({
    scopeDir: crossScope,
    pkgShortName: "writer",
    triple,
    version: writerPkg.version,
    binaryPrefix: "par1-writer",
    stagedBinaryPath: writerStagedBinary,
  });

  writeFileSync(
    join(crossCoreDir, "package.json"),
    JSON.stringify({ name: "par1-cross-core-smoke", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(crossCoreDir, "consumer.ts"),
    `import assert from "node:assert/strict";
import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";

// Separate @par1/core copies must produce distinct ParquetError constructors at runtime
// while still identifying each other via isParquetError().
assert.notStrictEqual(pr.ParquetError, pw.ParquetError);
const readerErr = new pr.ParquetError("io", "from reader core");
assert.equal(pw.isParquetError(readerErr), true);

export const events = pr.schema({
  id: pr.int64(),
  city: pr.string().nullable(),
});

// @ts-expect-error pw.input must enforce TypedSchema fields across core 0.2.0 / 0.2.1 (no Record fallback)
const _invalidRow: pw.input<typeof events> = { id: "invalid", city: null };
// @ts-expect-error spreading TypedSchema must still strip TypedSchemaBrand across versions
const _spreadNotTyped: typeof events = { ...events, fields: events.fields.slice(0, 1) };
function _compileOnlyBrandCheck(): void {
  // @ts-expect-error phantom schema brand method must not be callable
  events["~par1Schema"]();
}
void [_invalidRow, _spreadNotTyped, _compileOnlyBrandCheck];

const buf = pw.writeParquetToBufferSync(events, [
  { id: 1n, city: "Seoul" },
  { id: 2n, city: null },
]);
const batches = await pr.readParquet(buf, { requestedSchema: events, batchSize: 1 });
assert.equal(batches.length, 2);

// Passing ColumnBatch[] created by core 0.2.0 (@par1/reader) into core 0.2.1 (@par1/writer)
// must type-check with zero casts and preserve all rows at runtime.
const rewritten = await pw.writeParquetToBuffer(events, batches);
const rows = await pr.readParquetRows(rewritten, { requestedSchema: events });
assert.deepEqual(rows, [
  { id: 1n, city: "Seoul" },
  { id: 2n, city: null },
]);
console.log("cross-version @par1/core (0.2.0 vs 0.2.1) pack smoke ok");
`,
  );

  writeConsumerTsconfig(crossCoreDir, typesDir);
  runCommand(
    process.execPath,
    [tscScript, "-p", join(crossCoreDir, "tsconfig.json")],
    crossCoreDir,
  );
  runCommand(process.execPath, [join(crossCoreDir, "out", "consumer.js")], crossCoreDir, {
    env: cleanNativeOverrideEnv(),
  });
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
