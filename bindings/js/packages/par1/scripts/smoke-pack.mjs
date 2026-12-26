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
  packPackage,
  runCommand,
  stageNativeOptionalPackage,
  writeConsumerTsconfig,
  writeDefaultConsumerTsconfig,
} from "../../../scripts/pack-utils.mjs";
import { resolvePlatformTriple } from "../../../scripts/platform.mjs";

const jsDir = dirname(dirname(fileURLToPath(import.meta.url)));
const coreDir = resolve(jsDir, "..", "core");
const require = createRequire(import.meta.url);
const typesDir = dirname(dirname(require.resolve("@types/node/package.json")));
const tscScript = require.resolve("typescript/bin/tsc");

const triple = resolvePlatformTriple();
const binaryName = `par1.${triple}.node`;
const stagedBinary = join(jsDir, binaryName);
assert.ok(
  existsSync(stagedBinary),
  `Missing staged native addon ${stagedBinary}; run build:native first`,
);

const pkgJson = JSON.parse(readFileSync(join(jsDir, "package.json"), "utf8"));
const rootImport = join(jsDir, pkgJson.exports["."].import);
assert.ok(
  existsSync(rootImport),
  `Missing compiled TypeScript output at ${rootImport}; run build:ts first`,
);

const workDir = mkdtempSync(join(tmpdir(), "par1-pack-smoke-"));

try {
  const packDir = join(workDir, "tarballs");
  const consumerDir = join(workDir, "consumer");
  const scopeDir = join(consumerDir, "node_modules", "@par1");
  const corePkgDir = join(scopeDir, "core");
  const mainPkgDir = join(scopeDir, "par1");

  mkdirSync(packDir, { recursive: true });
  mkdirSync(corePkgDir, { recursive: true });
  mkdirSync(mainPkgDir, { recursive: true });

  // Pack @par1/core and @par1/par1 into an isolated consumer tree WITHOUT any
  // local par1.<triple>.node inside @par1/par1, verifying the optional
  // platform-package resolution path (@par1/par1-<triple>).
  const coreTgzPath = join(packDir, "core.tgz");
  const tgzPath = join(packDir, "par1.tgz");

  packPackage(coreDir, coreTgzPath);
  packPackage(jsDir, tgzPath);

  extractTgzStripFirst(coreTgzPath, corePkgDir);
  extractTgzStripFirst(tgzPath, mainPkgDir);

  assert.equal(
    existsSync(join(mainPkgDir, binaryName)),
    false,
    "Packed @par1/par1 tarball must not bundle platform .node binaries",
  );

  // Stage the matching platform optional package alongside @par1/par1.
  stageNativeOptionalPackage({
    scopeDir,
    pkgShortName: "par1",
    triple,
    version: pkgJson.version,
    binaryPrefix: "par1",
    stagedBinaryPath: stagedBinary,
  });

  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-consumer-smoke", private: true, type: "module" }, null, 2),
  );

  // Exporting the inferred schema and typed reader helpers under `declaration: true`
  // guarantees public `.d.ts` files never leak unexported internal symbols (TS2742).
  const consumerTs = `import assert from "node:assert/strict";
import {
  openParquet,
  openParquetSync,
  p,
  readParquet,
  readParquetRows,
  schema,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  type BatchInput,
  type ColumnBatch,
  type InferWriteRow,
  type MaterializeOptions,
  type RowInput,
  type Schema,
  type TypedSchema,
} from "@par1/par1";
import {
  isReaderAvailable,
  p as pr,
  readMetadataSync,
  // @ts-expect-error writer-only StatisticsLevel must not appear in packed @par1/par1/reader .d.ts
  type StatisticsLevel as _PackedReaderStats,
  // @ts-expect-error writer-only DataPageVersion must not appear in packed @par1/par1/reader .d.ts
  type DataPageVersion as _PackedReaderPageVer,
  // @ts-expect-error writer-only CompressionCodec must not appear in packed @par1/par1/reader .d.ts
  type CompressionCodec as _PackedReaderCompCodec,
  // @ts-expect-error writer-only AsyncWriteSink must not appear in packed @par1/par1/reader .d.ts
  type AsyncWriteSink as _PackedReaderWriteSink,
  type BlobLike,
  type PrimitiveColumnType,
  type ScanMetrics,
} from "@par1/par1/reader";
import {
  isWriterAvailable,
  p as pw,
  writeParquetToBufferSync,
  // @ts-expect-error reader-only ScanMetrics must not appear in packed @par1/par1/writer .d.ts
  type ScanMetrics as _PackedWriterScanMetrics,
  // @ts-expect-error reader-only FooterMode must not appear in packed @par1/par1/writer .d.ts
  type FooterMode as _PackedWriterFooterMode,
  // @ts-expect-error reader-only AsyncReadSource must not appear in packed @par1/par1/writer .d.ts
  type AsyncReadSource as _PackedWriterReadSource,
  type ColumnBatch as WriterColumnBatch,
  type ColumnView as WriterColumnView,
  type CompressionCodec,
  type ParquetWriter,
  type PrimitiveColumnView as WriterPrimitiveColumnView,
  type StatisticsLevel,
} from "@par1/par1/writer";

export const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
  vec: p.fixedList(p.float32(), 2),
});

export type EventRow = p.infer<typeof events>;
export type EventInput = p.input<typeof events>;
export type EventDateRow = p.output<typeof events, { int64: "number"; timestamps: "date" }>;
export type ReaderSubpathEvent = pr.infer<typeof events>;
export type WriterSubpathInput = pw.input<typeof events>;

// Verify emitted dist/*.d.ts preserves TypedSchemaBrand<TFields> nominal & generic identity.
const otherSchema = p.schema({ other: p.utf8(), empty: p.null() });
// @ts-expect-error distinct TypedSchemas must remain non-assignable in emitted .d.ts
const _wrongSchemaAssign: typeof otherSchema = events;
// @ts-expect-error spreading a TypedSchema must strip TypedSchemaBrand in emitted .d.ts
const _spreadNotTyped: typeof events = { ...events, fields: events.fields.slice(0, 1) };
// @ts-expect-error reader subpath p excludes writer APIs in emitted .d.ts
const _noReaderWriter = pr.writeParquet;
// @ts-expect-error writer subpath p excludes reader APIs in emitted .d.ts
const _noWriterReader = pw.openParquet;
export async function checkDistSchemaSoundness(buf: Uint8Array): Promise<void> {
  const bEvents = await getFirstTypedBatch(buf);
  if (bEvents !== null) {
    // @ts-expect-error ColumnBatch<typeof events> must not be assignable to ColumnBatch<typeof otherSchema>
    const _wrongBatch: ColumnBatch<typeof otherSchema> = bEvents;
    void _wrongBatch;
  }
  const aug = Object.assign(schema({ id: p.int32() }), { extra: "nope" as const });
  const augRows = await readParquetRows(buf, { requestedSchema: aug });
  const _augId: number = augRows[0]!.id;
  const augFile = await openParquet(buf, { requestedSchema: aug });
  // @ts-expect-error normalized file.schema must strip arbitrary extra properties in emitted .d.ts
  const _noAugExtra: string = augFile.schema.extra;
  void [_augId, _noAugExtra];
}
void [_wrongSchemaAssign, _spreadNotTyped, _noReaderWriter, _noWriterReader];

export function openTypedEvents(buf: Uint8Array) {
  return openParquet(buf, { requestedSchema: events });
}

export async function getFirstTypedBatch(buf: Uint8Array) {
  await using file = await openTypedEvents(buf);
  return await file.scan().nextBatch();
}

export function readDefaultEvents(buf: Uint8Array) {
  return readParquetRows(buf, { requestedSchema: events });
}

export function loadTyped<S extends TypedSchema<any>>(buf: Uint8Array, requestedSchema: S) {
  return readParquetRows(buf, { requestedSchema });
}

export function wrapGenericBatch<S extends Schema>(
  batch: ColumnBatch<S>,
  options?: MaterializeOptions,
) {
  return batch.toRows(options);
}

export function forwardWriterBatch(
  b: Parameters<ParquetWriter["writeBatch"]>[0],
): WriterColumnBatch {
  return b;
}

type _CheckTypes = [
  BlobLike,
  CompressionCodec,
  PrimitiveColumnType,
  ScanMetrics,
  StatisticsLevel,
  WriterColumnView,
  WriterPrimitiveColumnView,
  BatchInput,
  RowInput<typeof events>,
  InferWriteRow<typeof events>,
];

assert.equal(isReaderAvailable(), true);
assert.equal(isWriterAvailable(), true);

const syncBuf = writeParquetToBufferSync(events, {
  id: new BigInt64Array([1n, 2n]),
  city: ["Seoul", null],
  ts: new BigInt64Array([1_000_000n, 2_000_000n]),
  vec: new Float32Array([1, 2, 3, 4]),
});
assert.equal(readMetadataSync(syncBuf).numRows, 2);

const defaultRows = await readDefaultEvents(syncBuf);
const defaultId: bigint = defaultRows[0]!.id;
assert.equal(defaultId, 1n);

const rows = await readParquetRows(syncBuf, {
  requestedSchema: events,
  int64: "number",
  timestamps: "date",
});
const firstId: number = rows[0]!.id;
const firstDate: Date = rows[0]!.ts;
const firstVec: Float32Array = rows[0]!.vec;
assert.equal(firstId, 1);
assert.equal(rows[0]!.city, "Seoul");
assert.equal(rows[1]!.city, null);
assert.equal(firstDate.toISOString(), "1970-01-01T00:00:01.000Z");
assert.deepEqual(Array.from(firstVec), [1, 2]);

const chunks: Uint8Array[] = [];
const res = await withParquetWriter(
  { write(chunk) { chunks.push(chunk.slice()); } },
  events,
  { compression: "zstd" },
  async (w) => {
    await w.writeRows([
      { id: 3n, city: "Busan", ts: new Date("2025-01-01T00:00:00Z"), vec: new Float32Array([5, 6]) },
    ]);
  },
);
assert.equal(res.numRows, 1);

const asyncBuf = await writeParquetToBuffer(events, [
  { id: 4n, city: "Incheon", ts: new Date("2025-01-02T00:00:00Z"), vec: new Float32Array([7, 8]) },
]);
await using file = await openTypedEvents(asyncBuf);
const scan = file.scan();
const batch = await scan.nextBatch();
assert.ok(batch !== null);
const idCol = batch.column("id");
if (idCol.kind === "primitive" && idCol.type === "int64") {
  const vals: BigInt64Array = idCol.values;
  assert.equal(vals[0], 4n);
} else {
  assert.fail("expected int64 primitive column");
}
await scan.close();

// Round-trip ColumnBatch[] and SyncParquetScan directly into writers.
const readBatches = await readParquet(syncBuf, { requestedSchema: events, batchSize: 1 });
assert.equal(readBatches.length, 2);
const batchSinkChunks: Uint8Array[] = [];
const batchWriteRes = await writeParquet(
  { write(chunk) { batchSinkChunks.push(chunk.slice()); } },
  file.schema,
  readBatches,
);
assert.equal(batchWriteRes.numRows, 2);
using sf = openParquetSync(syncBuf, { requestedSchema: events });
const syncRoundtrip = writeParquetToBufferSync(sf.schema, sf.scan({ batchSize: 1 }));
assert.equal(readMetadataSync(syncRoundtrip).numRows, 2);

// Mixed ColumnBatch + row async iterable round-trip under consumer declaration: true.
async function* mixedStream() {
  yield readBatches[0]!;
  yield { id: 9n, city: "Daegu", ts: new Date("2025-01-03T00:00:00Z"), vec: new Float32Array([9, 10]) };
}
const mixedBuf = await writeParquetToBuffer(events, mixedStream());
assert.equal(readMetadataSync(mixedBuf).numRows, 2);
// End-to-end Zod-style p.* round-trip including p.null().
const pOnlySchema = p.schema({ id: p.int64(), note: p.string().nullable(), empty: p.null() });
const pOnlyInput: p.input<typeof pOnlySchema>[] = [{ id: 10n, note: "hi", empty: null }];
const pOnlyBuf = pw.writeParquetToBufferSync(pOnlySchema, pOnlyInput);
const pOnlyOut: p.infer<typeof pOnlySchema>[] = await pr.readParquetRows(pOnlyBuf, {
  requestedSchema: pOnlySchema,
});
assert.deepEqual(pOnlyOut, [{ id: 10n, note: "hi", empty: null }]);
console.log("consumer pack smoke ok");
`;

  writeFileSync(join(consumerDir, "consumer.ts"), consumerTs);
  writeConsumerTsconfig(consumerDir, typesDir);

  runCommand(process.execPath, [tscScript, "-p", join(consumerDir, "tsconfig.json")], consumerDir);

  // Verify default strict consumer settings (exactOptionalPropertyTypes: false, skipLibCheck: false)
  // and DOM lib compatibility (`new Blob([bytes])` with `writeParquetToBuffer*` return values).
  const defaultCheckTs = `import { p, type FilterObject, type FilterOperatorObject } from "@par1/par1";
import type { FilterInput } from "@par1/par1/reader";
import type { WriteOptions } from "@par1/par1/writer";

const okFilter: FilterObject = { id: 1, $and: [{ name: "a" }] };
const okOp: FilterOperatorObject = { $gte: 1, $lt: 10 };
// @ts-expect-error undefined column filter must still fail even with exactOptionalPropertyTypes: false
const badCol: FilterObject = { id: undefined };
// @ts-expect-error undefined $and must still fail even with exactOptionalPropertyTypes: false
const badAnd: FilterObject = { $and: undefined };
// @ts-expect-error unknown operator key must fail under default TS settings too
const badOpKey: FilterObject = { id: { $gteee: 2 } };
// @ts-expect-error array value on column must fail under default TS settings too
const badColArr: FilterObject = { id: [{ id: 1 }] };
// @ts-expect-error FilterExpr on column must fail under default TS settings too
const badColExpr: FilterObject = { id: p.col("id").eq(1) };
// @ts-expect-error invalid $or scalar must fail under default TS settings too
const badOrScalar: FilterObject = { $or: true };
// @ts-expect-error invalid mixed $or scalar must fail under default TS settings too
const badMixedOr: FilterObject = { id: 1, $or: 3 };
const _check: [typeof p, FilterInput, WriteOptions, FilterOperatorObject] | null = null;
void [okFilter, okOp, badCol, badAnd, badOpKey, badColArr, badColExpr, badOrScalar, badMixedOr, _check];

export async function checkDomBlobCompat(): Promise<void> {
  const s = p.schema({ id: p.int32() });
  const syncBytes = p.writeParquetToBufferSync(s, [{ id: 1 }]);
  const asyncBytes = await p.writeParquetToBuffer(s, [{ id: 2 }]);
  const syncBlob: Blob = new Blob([syncBytes]);
  const asyncBlob: Blob = new Blob([asyncBytes]);
  const syncSubBlob: Blob = new Blob([syncBytes.subarray(4)]);
  const asyncSubBlob: Blob = new Blob([asyncBytes.subarray(4)]);
  const syncFile: File = new File([syncBytes.subarray(1)], "out.parquet");
  const res: Response = new Response(asyncBytes.subarray(1));
  const typedSync: Uint8Array<ArrayBuffer> = syncBytes;
  const typedAsync: Uint8Array<ArrayBuffer> = asyncBytes;
  await p.readParquetRows(syncBlob, { requestedSchema: s });
  await p.readParquetRows(asyncBlob, { requestedSchema: s });
  await p.readParquetRows(syncFile, { requestedSchema: s });
  void [syncSubBlob, asyncSubBlob, res, typedSync, typedAsync];
}
`;
  // Ensure emitted writer .d.ts avoids TS 5.7+ generic Uint8Array<...> syntax so TS 5.4-5.6 stay compatible.
  const writerModDts = readFileSync(
    join(mainPkgDir, "dist", "engine", "writer", "mod.d.ts"),
    "utf8",
  );
  assert.equal(
    /Uint8Array</.test(writerModDts),
    false,
    "Emitted writer mod.d.ts must not rely on TS 5.7+ generic Uint8Array<...> syntax",
  );

  writeFileSync(join(consumerDir, "default-check.ts"), defaultCheckTs);
  const defaultTsconfig = writeDefaultConsumerTsconfig(consumerDir, typesDir, "default-check.ts");
  runCommand(process.execPath, [tscScript, "-p", defaultTsconfig], consumerDir);

  // Also compile default-check.ts with DOM lib enabled so BlobPart assignability is checked explicitly.
  const domTsconfig = join(consumerDir, "tsconfig.dom.json");
  writeFileSync(
    domTsconfig,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2023",
          lib: ["ES2023", "DOM", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          noEmit: true,
          strict: true,
          exactOptionalPropertyTypes: false,
          skipLibCheck: false,
          typeRoots: [typesDir],
          types: ["node"],
        },
        include: ["default-check.ts"],
      },
      null,
      2,
    ),
  );

  runCommand(process.execPath, [tscScript, "-p", domTsconfig], consumerDir);

  runCommand(process.execPath, [join(consumerDir, "out", "consumer.js")], consumerDir, {
    env: cleanNativeOverrideEnv(),
  });
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
