import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import {
  extractTgzStripFirst,
  linkPackageDir,
  packPackage,
  runCommand,
} from "./pack-utils.mjs";

const jsRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const packagesDir = join(jsRoot, "packages");
const coreDir = join(packagesDir, "core");
const par1Dir = join(packagesDir, "par1");
const readerDir = join(packagesDir, "reader");
const writerDir = join(packagesDir, "writer");
const s3Dir = join(packagesDir, "s3");

const par1Require = createRequire(join(par1Dir, "package.json"));
const s3Require = createRequire(join(s3Dir, "package.json"));
const typesDir = dirname(dirname(par1Require.resolve("@types/node/package.json")));
const awsSdkDir = dirname(s3Require.resolve("@aws-sdk/client-s3/package.json"));

function parseTscPath(argv) {
  let tscPath = process.env.TS_COMPAT_TSC;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--tsc") {
      tscPath = argv[i + 1];
      i += 1;
    } else if (arg.startsWith("--tsc=")) {
      tscPath = arg.slice("--tsc=".length);
    } else {
      console.error(`Unknown argument: ${arg}`);
      process.exit(2);
    }
  }

  return tscPath ? resolve(tscPath) : par1Require.resolve("typescript/bin/tsc");
}

const tscScript = parseTscPath(process.argv.slice(2));
assert.ok(existsSync(tscScript), `TypeScript compiler not found at ${tscScript}`);

for (const [name, dir] of [
  ["@par1/core", coreDir],
  ["@par1/par1", par1Dir],
  ["@par1/reader", readerDir],
  ["@par1/writer", writerDir],
  ["@par1/s3", s3Dir],
]) {
  const pkg = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
  const typesEntry = join(dir, pkg.exports["."].types);
  assert.ok(
    existsSync(typesEntry),
    `Missing compiled declarations for ${name} at ${typesEntry}; run build:ts first`,
  );
}

const tscVersion = execFileSync(process.execPath, [tscScript, "--version"], {
  encoding: "utf8",
}).trim();
console.log(`Testing consumer .d.ts compatibility with TypeScript (${tscVersion})`);

const workDir = mkdtempSync(join(tmpdir(), "par1-ts-compat-"));

try {
  const packDir = join(workDir, "tarballs");
  mkdirSync(packDir, { recursive: true });

  const coreTgz = join(packDir, "core.tgz");
  const par1Tgz = join(packDir, "par1.tgz");
  const readerTgz = join(packDir, "reader.tgz");
  const writerTgz = join(packDir, "writer.tgz");
  const s3Tgz = join(packDir, "s3.tgz");

  packPackage(coreDir, coreTgz);
  packPackage(par1Dir, par1Tgz);
  packPackage(readerDir, readerTgz);
  packPackage(writerDir, writerTgz);
  packPackage(s3Dir, s3Tgz);

  // ---------------------------------------------------------------------------
  // Consumer tree 1: all 5 packed packages with shared @par1/core.
  // Verified under three compiler profiles:
  //   1. strict + exactOptionalPropertyTypes: true + declaration: true (TS2742)
  //   2. strict + exactOptionalPropertyTypes: false + skipLibCheck: false (TS2411)
  //   3. DOM lib + strict + exactOptionalPropertyTypes: false + skipLibCheck: false
  // ---------------------------------------------------------------------------
  const consumerDir = join(workDir, "consumer");
  const scopeDir = join(consumerDir, "node_modules", "@par1");
  for (const [sub, tgz] of [
    ["core", coreTgz],
    ["par1", par1Tgz],
    ["reader", readerTgz],
    ["writer", writerTgz],
    ["s3", s3Tgz],
  ]) {
    const dest = join(scopeDir, sub);
    mkdirSync(dest, { recursive: true });
    extractTgzStripFirst(tgz, dest);
  }
  linkPackageDir(awsSdkDir, join(consumerDir, "node_modules", "@aws-sdk", "client-s3"));

  writeFileSync(
    join(consumerDir, "package.json"),
    JSON.stringify({ name: "par1-ts-compat-consumer", private: true, type: "module" }, null, 2),
  );

  writeFileSync(
    join(consumerDir, "strict-decl.ts"),
    `import {
  p,
  type AnyFieldDef,
  type AsyncBufferSource,
  type AsyncReadSource,
  type ColumnBatch,
  type FilterExpr,
  type FilterObject,
  type HttpSource,
  type PrimitiveTypeName,
  type SizedReadSource,
  type SuffixReadSource,
} from "@par1/par1";
import {
  p as pr,
  // @ts-expect-error writer-only AsyncWriteSink must not appear in @par1/reader
  type AsyncWriteSink as _NoWriteSink,
  // @ts-expect-error writer-only StatisticsLevel must not appear in @par1/reader
  type StatisticsLevel as _NoStats,
} from "@par1/reader";
import {
  p as pw,
  // @ts-expect-error reader-only AsyncReadSource must not appear in @par1/writer
  type AsyncReadSource as _NoReadSource,
  // @ts-expect-error reader-only SizedReadSource must not appear in @par1/writer
  type SizedReadSource as _NoSizedReadSource,
  // @ts-expect-error reader-only SuffixReadSource must not appear in @par1/writer
  type SuffixReadSource as _NoSuffixReadSource,
  // @ts-expect-error reader-only ScanMetrics must not appear in @par1/writer
  type ScanMetrics as _NoScanMetrics,
} from "@par1/writer";
import {
  s3,
  type S3ClientLike,
  type S3ReadSource,
  type S3WriteSink,
} from "@par1/s3";

export const reusableFields: Record<string, AnyFieldDef> = {
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
  vec: p.fixedList(p.float32(), 2),
  tags: p.map(p.string(), p.int32()),
};

export const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
  vec: p.fixedList(p.float32(), 2),
  tags: p.map(p.string(), p.int32()),
  empty: p.null(),
});

export type EventOutput = p.infer<typeof events>;
export type EventInput = p.input<typeof events>;
export type EventDateOutput = p.output<typeof events, { int64: "string"; timestamps: "date" }>;

// @ts-expect-error p.map() must reject nullable key definitions
export const _badMap = p.map(p.string().nullable(), p.int32());

// @ts-expect-error spreading TypedSchema must strip TypedSchemaBrand
export const _spreadSchema: typeof events = { ...events, fields: events.fields.slice(0, 1) };

// Export narrowed ColumnView return types under declaration: true to catch TS4058 regressions.
export function getInt32Column(batch: ColumnBatch) {
  const col = batch.column("id");
  if (col.kind !== "primitive" || col.type !== "int32") {
    throw new Error("expected int32 column");
  }
  return col;
}

export function getInt32DictColumn(batch: ColumnBatch) {
  const col = batch.column("city");
  if (col.kind !== "dictionary" || col.keyType !== "int32") {
    throw new Error("expected int32 dictionary column");
  }
  return col;
}

// Generic MaterializeOptions wrappers must compile cleanly and preserve exact return types.
export function convertGenericBatch<const M extends p.MaterializeOptions>(
  batch: ColumnBatch<typeof events>,
  opts: M,
) {
  return batch.toRows(opts);
}

export function readGenericEvents<const M extends p.MaterializeOptions>(
  bytes: Uint8Array,
  opts: M,
) {
  return p.readParquetRows(bytes, {
    requestedSchema: events,
    ...opts,
  });
}

export async function checkPublicInvariants(
  bytes: Uint8Array,
  client: S3ClientLike,
  batch: ColumnBatch<typeof events>,
): Promise<EventOutput[]> {
  // Narrowed factory return types expose runtime-guaranteed members directly.
  const bufSrc: AsyncBufferSource = p.createAsyncBufferSource(bytes);
  const _bufLen: number = bufSrc.byteLength;
  const _bufSuffix = bufSrc.readSuffix(64);
  const httpSrc: HttpSource = p.createHttpSource("https://example.com/data.parquet");
  const _httpSuffix = httpSrc.readSuffix(64);
  const s3Src: S3ReadSource = s3.createSource({ client, uri: "s3://bucket/a.parquet" });
  const _s3Suffix = s3Src.readSuffix(64);
  const s3Sink: S3WriteSink = s3.createSink({ client, uri: "s3://bucket/b.parquet" });
  const _sinkClose: Promise<void> = s3Sink.close();
  const _sinkAbort: Promise<void> = s3Sink.abort();
  const _prim: PrimitiveTypeName = "int64";

  // AsyncReadSource requires readAt + (byteLength or readSuffix).
  const okSized: AsyncReadSource = {
    byteLength: 10,
    async readAt(_o, l) { return new Uint8Array(l); },
  };
  const okSuffix: AsyncReadSource = {
    async readAt(_o, l) { return new Uint8Array(l); },
    async readSuffix() { return { fileSize: 0, data: new Uint8Array(0) }; },
  };
  const _sizedIface: SizedReadSource = okSized;
  const _suffixIface: SuffixReadSource = okSuffix;
  // @ts-expect-error AsyncReadSource requires either byteLength or readSuffix
  const _badSource: AsyncReadSource = {
    async readAt(_o, l) { return new Uint8Array(l); },
  };

  // FilterExpr opacity and FilterObject tightening.
  const _expr: FilterExpr = p.col("id").ge(10);
  // @ts-expect-error forged plain object is not a FilterExpr
  const _forgedExpr: FilterExpr = { __par1Filter: true, op: "and", children: [] };
  const _okFilter: FilterObject = { id: { $gte: 10 }, $or: [{ city: "Seoul" }] };
  // @ts-expect-error unknown operator key rejected
  const _badOp: FilterObject = { id: { $gteee: 10 } };
  // @ts-expect-error array on column slot rejected
  const _badArr: FilterObject = { id: [{ id: 1 }] };
  // @ts-expect-error FilterExpr on column slot rejected
  const _badColExpr: FilterObject = { id: _expr };
  // @ts-expect-error invalid $or scalar rejected
  const _badOrScalar: FilterObject = { $or: true };
  // @ts-expect-error invalid $and scalar rejected
  const _badAndScalar: FilterObject = { $and: 1 };
  // @ts-expect-error invalid $not scalar rejected
  const _badNotScalar: FilterObject = { $not: "wrong" };
  // @ts-expect-error invalid mixed $or scalar rejected
  const _badMixedOr: FilterObject = { id: 1, $or: 3 };

  // Generic wrappers preserve exact materialized field types.
  const _wrappedBatchId: string = convertGenericBatch(batch, { int64: "string" })[0]!.id;
  const _wrappedReadRows = await readGenericEvents(bytes, { int64: "string" });
  const _wrappedReadId: string = _wrappedReadRows[0]!.id;

  // @ts-expect-error @par1/reader excludes writeParquet
  const _noWrite = pr.writeParquet;
  // @ts-expect-error @par1/writer excludes openParquet
  const _noOpen = pw.openParquet;

  void [
    _bufLen,
    _bufSuffix,
    _httpSuffix,
    _s3Suffix,
    _sinkClose,
    _sinkAbort,
    _prim,
    _sizedIface,
    _suffixIface,
    _badSource,
    _forgedExpr,
    _okFilter,
    _badOp,
    _badArr,
    _badColExpr,
    _badOrScalar,
    _badAndScalar,
    _badNotScalar,
    _badMixedOr,
    _wrappedBatchId,
    _wrappedReadId,
    _noWrite,
    _noOpen,
  ];
  return p.readParquetRows(bytes, { requestedSchema: events });
}
`,
  );

  writeFileSync(
    join(consumerDir, "default-strict.ts"),
    `import {
  p,
  type AsyncReadSource,
  type ColumnBatch,
  type FilterObject,
  type FilterOperatorObject,
  type WriteOptions,
} from "@par1/par1";
import { p as pr, type FilterInput } from "@par1/reader";
import { p as pw, type ParquetWriter } from "@par1/writer";
import { ParquetError, isParquetError, type AnyFieldDef } from "@par1/core";

const events = p.schema({ id: p.int64(), city: p.string().nullable() });
const okFilter: FilterObject = { id: 1, $and: [{ city: "Seoul" }] };
const okOp: FilterOperatorObject = { $gte: 1, $lt: 10 };
// @ts-expect-error undefined column filter must fail with exactOptionalPropertyTypes: false
const badCol: FilterObject = { id: undefined };
// @ts-expect-error undefined $and must fail with exactOptionalPropertyTypes: false
const badAnd: FilterObject = { $and: undefined };
// @ts-expect-error unknown operator key must fail with exactOptionalPropertyTypes: false
const badOp: FilterObject = { id: { $gteee: 1 } };
// @ts-expect-error array value on column must fail with exactOptionalPropertyTypes: false
const badArr: FilterObject = { id: [{ id: 1 }] };
// @ts-expect-error FilterExpr on column must fail with exactOptionalPropertyTypes: false
const badExpr: FilterObject = { id: p.col("id").eq(1) };
// @ts-expect-error invalid $or scalar must fail with exactOptionalPropertyTypes: false
const badOrScalar: FilterObject = { $or: true };
// @ts-expect-error invalid $and scalar must fail with exactOptionalPropertyTypes: false
const badAndScalar: FilterObject = { $and: 1 };
// @ts-expect-error invalid $not scalar must fail with exactOptionalPropertyTypes: false
const badNotScalar: FilterObject = { $not: "wrong" };
// @ts-expect-error invalid mixed $or scalar must fail with exactOptionalPropertyTypes: false
const badMixedOr: FilterObject = { id: 1, $or: 3 };

export async function checkDefaultStrict(bytes: Uint8Array): Promise<void> {
  const rows = await p.readParquetRows(bytes, { requestedSchema: events, int64: "string" });
  const _id: string = rows[0]!.id;
  const rRows = await pr.readParquetRows(bytes, { requestedSchema: events });
  const _rid: bigint = rRows[0]!.id;
  const encoded = pw.writeParquetToBufferSync(events, [{ id: 1n, city: null }]);
  void [_id, _rid, encoded];
}

const _refs: [
  typeof p,
  typeof pr,
  typeof pw,
  typeof ParquetError,
  typeof isParquetError,
  AnyFieldDef,
  AsyncReadSource,
  ColumnBatch<typeof events>,
  FilterInput,
  WriteOptions,
  ParquetWriter<typeof events>,
  FilterObject,
  FilterOperatorObject,
] | null = null;
void [
  okFilter,
  okOp,
  badCol,
  badAnd,
  badOp,
  badArr,
  badExpr,
  badOrScalar,
  badAndScalar,
  badNotScalar,
  badMixedOr,
  _refs,
];
`,
  );

  writeFileSync(
    join(consumerDir, "dom-compat.ts"),
    `import { p } from "@par1/par1";
import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";

export async function checkDomCompat(): Promise<void> {
  const events = p.schema({ id: p.int32(), name: p.string() });
  const syncBytes = p.writeParquetToBufferSync(events, [{ id: 1, name: "a" }]);
  const asyncBytes = await pw.writeParquetToBuffer(events, [{ id: 2, name: "b" }]);

  const syncBlob: Blob = new Blob([syncBytes]);
  const asyncBlob: Blob = new Blob([asyncBytes]);
  const syncSubBlob: Blob = new Blob([syncBytes.subarray(4)]);
  const asyncSubBlob: Blob = new Blob([asyncBytes.subarray(4)]);
  const syncFile: File = new File([syncBytes.subarray(1)], "events.parquet");
  const resp: Response = new Response(asyncBytes.subarray(1));

  const r1 = await p.readParquetRows(syncBlob, { requestedSchema: events });
  const r2 = await pr.readParquetRows(syncFile, { requestedSchema: events });
  const _id1: number = r1[0]!.id;
  const _name2: string = r2[0]!.name;
  void [asyncBlob, syncSubBlob, asyncSubBlob, resp, _id1, _name2];
}
`,
  );

  const strictDeclTsconfig = join(consumerDir, "tsconfig.strict-decl.json");
  writeFileSync(
    strictDeclTsconfig,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2022",
          lib: ["ES2023", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          declaration: true,
          strict: true,
          exactOptionalPropertyTypes: true,
          verbatimModuleSyntax: true,
          skipLibCheck: true,
          typeRoots: [typesDir],
          types: ["node"],
          outDir: "./out-strict",
        },
        include: ["strict-decl.ts"],
      },
      null,
      2,
    ),
  );

  const defaultStrictTsconfig = join(consumerDir, "tsconfig.default-strict.json");
  writeFileSync(
    defaultStrictTsconfig,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2022",
          lib: ["ES2023", "DOM", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          noEmit: true,
          strict: true,
          exactOptionalPropertyTypes: false,
          skipLibCheck: false,
          types: [],
        },
        include: ["default-strict.ts"],
      },
      null,
      2,
    ),
  );

  const domCompatTsconfig = join(consumerDir, "tsconfig.dom-compat.json");
  writeFileSync(
    domCompatTsconfig,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2022",
          lib: ["ES2023", "DOM", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          noEmit: true,
          strict: true,
          exactOptionalPropertyTypes: false,
          skipLibCheck: false,
          types: [],
        },
        include: ["dom-compat.ts"],
      },
      null,
      2,
    ),
  );

  runCommand(process.execPath, [tscScript, "-p", strictDeclTsconfig], consumerDir);
  runCommand(process.execPath, [tscScript, "-p", defaultStrictTsconfig], consumerDir);
  runCommand(process.execPath, [tscScript, "-p", domCompatTsconfig], consumerDir);

  // ---------------------------------------------------------------------------
  // Consumer tree 2: cross-version @par1/core (0.2.0 under @par1/reader and
  // 0.2.1 under @par1/writer) with skipLibCheck: false.
  // ---------------------------------------------------------------------------
  const crossDir = join(workDir, "cross-core");
  const crossScope = join(crossDir, "node_modules", "@par1");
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

  const writerCorePkgPath = join(writerCoreDir, "package.json");
  const writerCorePkg = JSON.parse(readFileSync(writerCorePkgPath, "utf8"));
  const [maj, min, pat] = writerCorePkg.version.split(".").map(Number);
  writerCorePkg.version = `${maj}.${min}.${pat + 1}`;
  writeFileSync(writerCorePkgPath, JSON.stringify(writerCorePkg, null, 2));

  writeFileSync(
    join(crossDir, "package.json"),
    JSON.stringify({ name: "par1-ts-compat-cross-core", private: true, type: "module" }, null, 2),
  );
  writeFileSync(
    join(crossDir, "cross-core.ts"),
    `import { p as pr } from "@par1/reader";
import { p as pw } from "@par1/writer";

export const events = pr.schema({ id: pr.int64(), city: pr.string().nullable() });

// @ts-expect-error pw.input must enforce TypedSchema fields across distinct core patch versions
const _badRow: pw.input<typeof events> = { id: "invalid", city: null };
// @ts-expect-error spread must strip TypedSchemaBrand across versions
const _badSpread: typeof events = { ...events, fields: events.fields.slice(0, 1) };
void [_badRow, _badSpread];

export async function roundtrip(buf: Uint8Array): Promise<void> {
  const batches = await pr.readParquet(buf, { requestedSchema: events });
  const encoded = await pw.writeParquetToBuffer(events, batches);
  const rows = await pr.readParquetRows(encoded, { requestedSchema: events });
  const _id: bigint = rows[0]!.id;
  void _id;
}
`,
  );

  const crossTsconfig = join(crossDir, "tsconfig.json");
  writeFileSync(
    crossTsconfig,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2022",
          lib: ["ES2023", "DOM", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          noEmit: true,
          strict: true,
          exactOptionalPropertyTypes: false,
          skipLibCheck: false,
          types: [],
        },
        include: ["cross-core.ts"],
      },
      null,
      2,
    ),
  );

  runCommand(process.execPath, [tscScript, "-p", crossTsconfig], crossDir);

  console.log(`ts-compat smoke ok (${tscVersion})`);
} finally {
  rmSync(workDir, { recursive: true, force: true });
}
