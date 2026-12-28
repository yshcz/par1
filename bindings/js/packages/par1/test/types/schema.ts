/**
 * Compile-time verification for schema DSL, Zod-style `p` namespaces,
 * `ColumnsOf<S>`, `InferReadRow` / `InferWriteRow`, TypedSchema branding,
 * and root vs subpath domain type ownership.
 */
import {
  int64,
  nullType,
  p,
  schema,
  string as strType,
  // @ts-expect-error removed redundant InferRow alias in favor of p.infer / InferReadRow / InferWriteRow
  type InferRow as _RemovedInferRow,
  // @ts-expect-error internal schema-freeze helpers must not leak into public root exports
  type freezeSchema as _LeakedRootFreeze,
  // @ts-expect-error internal schema-freeze helpers must not leak into public root exports
  type snapshotSchema as _LeakedRootSnapshot,
  // @ts-expect-error internal helper PrimitiveColumnArrayMap is no longer publicly exported
  type PrimitiveColumnArrayMap as _InternalPrimArrMap,
  // @ts-expect-error internal helper FixedListElementValue is no longer publicly exported
  type FixedListElementValue as _InternalFixedListVal,
  // @ts-expect-error internal helper MapRowValue is no longer publicly exported
  type MapRowValue as _InternalMapRowVal,
  type AnyFieldDef,
  type BinaryLayout,
  type BoundingBox,
  type ColumnEncoding,
  type ColumnsOf,
  type CompressionCodec,
  type DataPageVersion,
  type DataType,
  type DictColumnViewOf,
  type EdgeInterpolationAlgorithm,
  type FetchPolicy,
  type FieldMatching,
  type FileMetadata,
  type FooterMode,
  type GeographyFieldOptions,
  type GeometryFieldOptions,
  type GeospatialStatistics,
  type InferReadRow,
  type InferWriteRow,
  type IoHints,
  type PageIndexPolicy,
  type PrimitiveColumnViewOf,
  type PrimitiveTypeName,
  type ScanMetrics,
  type StatisticsLevel,
  type Utf8Mode,
  type WireCompressionCodec,
} from "../../ts/index.js";
import * as par1Ns from "../../ts/index.js";
import {
  p as pw,
  // @ts-expect-error internal schema-freeze helpers must not leak into public writer exports
  type freezeSchema as _LeakedWriterFreeze,
  // @ts-expect-error reader-only ScanMetrics must not be exported from @par1/par1/writer
  type ScanMetrics as _LeakedWriterScanMetrics,
  // @ts-expect-error reader-only FileMetadata must not be exported from @par1/par1/writer
  type FileMetadata as _LeakedWriterFileMetadata,
  // @ts-expect-error reader-only FooterMode must not be exported from @par1/par1/writer
  type FooterMode as _LeakedWriterFooterMode,
  // @ts-expect-error reader-only FetchPolicy must not be exported from @par1/par1/writer
  type FetchPolicy as _LeakedWriterFetchPolicy,
  // @ts-expect-error reader-only PageIndexPolicy must not be exported from @par1/par1/writer
  type PageIndexPolicy as _LeakedWriterPageIndexPolicy,
  // @ts-expect-error reader-only Utf8Mode must not be exported from @par1/par1/writer
  type Utf8Mode as _LeakedWriterUtf8Mode,
  // @ts-expect-error reader-only FieldMatching must not be exported from @par1/par1/writer
  type FieldMatching as _LeakedWriterFieldMatching,
  // @ts-expect-error reader-only IoHints must not be exported from @par1/par1/writer
  type IoHints as _LeakedWriterIoHints,
  // @ts-expect-error reader-only WireCompressionCodec must not be exported from @par1/par1/writer
  type WireCompressionCodec as _LeakedWriterWireCodec,
  // @ts-expect-error reader-only BoundingBox must not be exported from @par1/par1/writer
  type BoundingBox as _LeakedWriterBoundingBox,
  // @ts-expect-error reader-only GeospatialStatistics must not be exported from @par1/par1/writer
  type GeospatialStatistics as _LeakedWriterGeoStats,
  type BinaryLayout as WriterBinaryLayout,
  type ColumnEncoding as WriterColumnEncoding,
  type CompressionCodec as WriterCompressionCodec,
  type DataPageVersion as WriterDataPageVersion,
  type EdgeInterpolationAlgorithm as WriterEdgeAlgorithm,
  type StatisticsLevel as WriterStatisticsLevel,
} from "../../ts/writer/index.js";
import {
  p as pr,
  schema as readerSchema,
  // @ts-expect-error internal schema-freeze helpers must not leak into public reader exports
  type snapshotSchema as _LeakedReaderSnapshot,
  // @ts-expect-error writer-only StatisticsLevel must not be exported from @par1/par1/reader
  type StatisticsLevel as _LeakedReaderStatsLevel,
  // @ts-expect-error writer-only DataPageVersion must not be exported from @par1/par1/reader
  type DataPageVersion as _LeakedReaderPageVer,
  // @ts-expect-error writer-only ColumnEncoding must not be exported from @par1/par1/reader
  type ColumnEncoding as _LeakedReaderColEncoding,
  // @ts-expect-error writer-only CompressionCodec must not be exported from @par1/par1/reader
  type CompressionCodec as _LeakedReaderCompressionCodec,
  type AsyncBufferInput,
  type BinaryLayout as ReaderBinaryLayout,
  type BlobLike,
  type BoundingBox as ReaderBoundingBox,
  type CompiledCodec,
  type CompiledFeatures,
  type EdgeInterpolationAlgorithm as ReaderEdgeAlgorithm,
  type FetchPolicy as ReaderFetchPolicy,
  type FileMetadata as ReaderFileMetadata,
  type Float16ArrayLike,
  type FooterMode as ReaderFooterMode,
  type GeospatialStatistics as ReaderGeospatialStatistics,
  type IoHints as ReaderIoHints,
  type PrimitiveColumnType,
  type ScanMetrics as ReaderScanMetrics,
  type SyncOpenOptions,
  type SyncScanOptions,
  type WireCompressionCodec as ReaderWireCodec,
} from "../../ts/reader/index.js";
import { events, type EventRow } from "./shared.js";

type EventWriteRow = InferWriteRow<typeof events>;
type EventCols = ColumnsOf<typeof events>;
type EventReadDefault = InferReadRow<typeof events>;
type EventReadDates = InferReadRow<
  typeof events,
  { int64: "number"; timestamps: "date"; decimal: "bigint"; uuid: "bytes" }
>;

// Verify Zod-style p namespace (`import { p }`, `import * as par1Ns`, subpath `pr`/`pw`, and named constructors).
const pEvent = p.schema({
  id: p.int64(),
  name: p.string().nullable(),
  empty: p.null(),
  score: p.float32(),
  ts: p.timestamp("microsecond", "UTC"),
  vec: p.fixedList(p.float32(), 2),
});
const flatNamedSchema = schema({
  id: int64(),
  name: strType().nullable(),
  empty: nullType(),
});
type PEvent = p.infer<typeof pEvent>;
type PEventOutput = p.output<typeof pEvent>;
type PEventInput = p.input<typeof pEvent>;
type PEventCustom = p.infer<typeof pEvent, { int64: "number"; timestamps: "date" }>;
type NsEvent = par1Ns.infer<typeof pEvent>;
type ReaderPEvent = pr.infer<typeof pEvent>;
type WriterPEventInput = pw.input<typeof pEvent>;

// p.infer === p.output === InferReadRow (default output is also assignable to p.input).
const _pOutCheck: PEventOutput = {} as PEvent;
const _pInFromOut: PEventInput = _pOutCheck;
const _pWriteEq: EventWriteRow = {} as EventRow;
const _pWriteEqBack: EventRow = _pWriteEq;
const _pNsEq: NsEvent = _pOutCheck;
const _pReaderEq: ReaderPEvent = _pOutCheck;
const _pWriterEq: WriterPEventInput = _pInFromOut;
const _pCustomId: number = ({} as PEventCustom).id;
const _pCustomTs: Date = ({} as PEventCustom).ts;
const _pEmpty: null = _pOutCheck.empty;
// @ts-expect-error p.infer defaults int64 to bigint, not number
const _pBadDefaultId: number = _pOutCheck.id;
// @ts-expect-error p does not self-nest p.p
const _noSelfNest = p.p;
// @ts-expect-error reader subpath p excludes writer APIs
const _noReaderWrite = pr.writeParquet;
// @ts-expect-error writer subpath p excludes reader APIs
const _noWriterRead = pw.openParquet;
// @ts-expect-error redundant t namespace was removed in favor of p
const _noRedundantT = p.t;
// @ts-expect-error stream sink adapter is internal (pass WritableStream directly)
const _noStreamSink = pw.getStreamSink;
void [
  flatNamedSchema,
  _pWriteEqBack,
  _pNsEq,
  _pReaderEq,
  _pWriterEq,
  _pCustomId,
  _pCustomTs,
  _pEmpty,
  _pBadDefaultId,
  _noSelfNest,
  _noReaderWrite,
  _noWriterRead,
  _noRedundantT,
  _noStreamSink,
];

const validColName: EventCols = "city";
const validNestedCol: EventCols = "nested.code";
const validDeepNestedCol: EventCols = "nested.inner.flag";
// @ts-expect-error unknown column name must be rejected by ColumnsOf<S>
const badColName: EventCols = "nonexistent";
// @ts-expect-error unknown nested struct path must be rejected by ColumnsOf<S>
const badNestedCol: EventCols = "nested.missing";
void [validColName, validNestedCol, validDeepNestedCol, badColName, badNestedCol];

// Verify reader subpath exports previously missing types and shared schema DSL.
type _SubpathChecks = [
  AsyncBufferInput,
  BlobLike,
  CompiledCodec,
  CompiledFeatures,
  Float16ArrayLike,
  PrimitiveColumnType,
  PrimitiveTypeName,
  SyncOpenOptions,
  SyncScanOptions,
];
const _readerOnlySchema = readerSchema({ x: pr.int32() });
const _anyField: AnyFieldDef = p.int32();
const _reusableFields = {
  id: p.int32(),
  name: p.string().nullable(),
  nested: p.struct({ ok: p.boolean() }),
} satisfies Record<string, p.AnyFieldDef>;
const _reusableSchema = p.schema(_reusableFields);
// @ts-expect-error map key must be non-nullable
p.map(p.string().nullable(), p.int32());
// @ts-expect-error nullType cannot be used as a map key
p.map(p.null(), p.int32());
const _validNullableMapVal = p.map(p.string(), p.int32().nullable());
const _subpathMarker: _SubpathChecks | null = null;
void [_readerOnlySchema, _anyField, _reusableSchema, _validNullableMapVal, _subpathMarker];

const invalidRow: EventRow = {
  id: 1n,
  // @ts-expect-error city must be string | null
  city: 123,
  embedding: new Float32Array(4),
  nullableEmb: [1, null, 3, 4],
  // @ts-expect-error p.fixedList(p.utf8(), 2) must reject Float32Array
  labels: new Float32Array(2),
  attrs: new Map([["env", 1]]),
  createdAt: new Date(),
  day: new Date(),
  price: "12.34",
  uid: "10111213-1415-1617-1819-1a1b1c1d1e1f",
  nested: { code: 200, inner: { flag: true } },
};
void invalidRow;

// Verify InferReadRow matches runtime materialization policies.
function verifyReadInference(def: EventReadDefault, custom: EventReadDates): void {
  const _idDefault: bigint = def.id;
  const _city: string | null = def.city;
  const _emb: Float32Array = def.embedding;
  const _nullEmb: Float32Array | (number | null)[] = def.nullableEmb;
  const _labels: string[] = def.labels;
  const _attrs: Map<string, number> = def.attrs;
  const _tsDefault: bigint = def.createdAt;
  const _dayDefault: number = def.day;
  const _priceDefault: string = def.price;
  const _uidDefault: string = def.uid;
  const _nestedFlag: boolean = def.nested.inner.flag;

  const _idNum: number = custom.id;
  const _tsDate: Date = custom.createdAt;
  const _dayDate: Date = custom.day;
  const _priceBig: bigint = custom.price;
  const _uidBytes: Uint8Array = custom.uid;

  // @ts-expect-error default int64 mode is bigint, not number
  const _badId: number = def.id;
  // @ts-expect-error timestamps: "date" yields Date, not bigint
  const _badTs: bigint = custom.createdAt;
  void [
    _idDefault,
    _city,
    _emb,
    _nullEmb,
    _labels,
    _attrs,
    _tsDefault,
    _dayDefault,
    _priceDefault,
    _uidDefault,
    _nestedFlag,
    _idNum,
    _tsDate,
    _dayDate,
    _priceBig,
    _uidBytes,
    _badId,
    _badTs,
  ];
}
void verifyReadInference;

// Verify geospatial DataType variants, builders, and row inference.
const geoSchemaDsl = p.schema({
  geom: p.geometry({ crs: "OGC:CRS84" }),
  geomOpt: p.geometry({ layout: "large-binary" }).nullable(),
  geog: p.geography({ algorithm: "karney" }),
  geogOpt: p.geography({ crs: "OGC:CRS84", layout: "binary-view" }).nullable(),
});
type GeoReadRow = p.infer<typeof geoSchemaDsl>;
type GeoWriteRow = p.input<typeof geoSchemaDsl>;
const _geoReadCheck: GeoReadRow = {
  geom: new Uint8Array(),
  geomOpt: null,
  geog: new Uint8Array(),
  geogOpt: new Uint8Array(),
};
const _geoWriteCheck: GeoWriteRow = _geoReadCheck;
const _geoOptsCheck: [GeometryFieldOptions, GeographyFieldOptions] = [
  { crs: "EPSG:4326", layout: "binary" },
  { crs: null, algorithm: "vincenty", layout: "large-binary" },
];
// @ts-expect-error geometry() rejects unknown option keys
p.geometry({ srid: 4326 });
// @ts-expect-error geography() rejects unknown edge interpolation algorithms
p.geography({ algorithm: "geodesic" });
void [_geoReadCheck, _geoWriteCheck, _geoOptsCheck];

const _geoTypes: readonly DataType[] = [
  { kind: "geometry" },
  { kind: "geometry", crs: null },
  { kind: "geometry", crs: "OGC:CRS84", layout: "large-binary" },
  { kind: "geography" },
  { kind: "geography", crs: null, algorithm: null },
  { kind: "geography", crs: "OGC:CRS84", algorithm: "karney", layout: "binary-view" },
];
const _badGeoAlg: DataType = {
  kind: "geography",
  // @ts-expect-error unknown edge interpolation algorithm must be rejected at compile time
  algorithm: "geodesic",
};
const _badGeoLayout: DataType = {
  kind: "geometry",
  // @ts-expect-error invalid binary layout must be rejected at compile time
  layout: "fixed",
};
void [_geoTypes, _badGeoAlg, _badGeoLayout];

// Verify root re-exports both reader-owned and writer-owned domain types.
type _DomainOwnedTypes = [
  BinaryLayout,
  BoundingBox,
  EdgeInterpolationAlgorithm,
  GeospatialStatistics,
  WriterBinaryLayout,
  WriterEdgeAlgorithm,
  ReaderBinaryLayout,
  ReaderBoundingBox,
  ReaderEdgeAlgorithm,
  ReaderGeospatialStatistics,
  ColumnEncoding,
  CompressionCodec,
  DataPageVersion,
  StatisticsLevel,
  FetchPolicy,
  FieldMatching,
  FileMetadata,
  FooterMode,
  IoHints,
  PageIndexPolicy,
  ScanMetrics,
  Utf8Mode,
  WireCompressionCodec,
  WriterColumnEncoding,
  WriterCompressionCodec,
  WriterDataPageVersion,
  WriterStatisticsLevel,
  ReaderFetchPolicy,
  ReaderFileMetadata,
  ReaderFooterMode,
  ReaderIoHints,
  ReaderScanMetrics,
  ReaderWireCodec,
];
const _domainMarker: _DomainOwnedTypes | null = null;
void _domainMarker;
