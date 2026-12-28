/**
 * Compile-time verification for reader APIs: schema-driven row inference,
 * optional/union MaterializeOptions distribution, ColumnBatch branding,
 * ColumnView narrowing, FilterObject/FilterOperatorObject strictness, and
 * sync option safety.
 */
import {
  col,
  createAsyncBufferSource,
  createHttpSource,
  openParquet,
  openParquetSync,
  p,
  readMetadataSync,
  readParquet,
  readParquetRows,
  schema,
  type AsyncBufferSource,
  type AsyncReadSource,
  type BoundingBox,
  type ColumnBatch,
  type ColumnView,
  type FilterExpr,
  type FilterInput,
  type FilterObject,
  type FilterOperatorObject,
  type GeospatialStatistics,
  type HttpSource,
  type MaterializeOptions,
  type SizedReadSource,
  type SuffixReadResult,
  type SuffixReadSource,
} from "../../ts/index.js";
import { events } from "./shared.js";

// Verify ColumnView discriminated union narrowing on primitive type and dict keyType.
export function verifyColumnViewNarrowing(colView: ColumnView): void {
  if (colView.kind === "primitive") {
    if (colView.type === "int64") {
      const vals: BigInt64Array = colView.values;
      // @ts-expect-error int64 primitive values cannot be assigned to Int32Array
      const wrong: Int32Array = colView.values;
      void [vals, wrong];
    } else if (colView.type === "float32") {
      const vals: Float32Array = colView.values;
      const elem: number | null | undefined = colView.at(0);
      void [vals, elem];
    } else if (colView.type === "timestamp") {
      const vals: BigInt64Array = colView.values;
      const tz: string | null | undefined = colView.timezone;
      void [vals, tz];
    } else if (colView.type === "interval") {
      const vals: Uint8Array = colView.values;
      void vals;
    }
  } else if (colView.kind === "dictionary") {
    if (colView.keyType === "int32") {
      const keys: Int32Array = colView.keys;
      // @ts-expect-error int32 dict keys cannot be assigned to Uint16Array
      const wrong: Uint16Array = colView.keys;
      void [keys, wrong];
    }
  } else if (colView.kind === "fixedSizeBinary") {
    const raw: Uint8Array | null | undefined = colView.at(0);
    // @ts-expect-error fixedSizeBinary.at() returns Uint8Array | null | undefined, never string
    const asStr: string | null | undefined = colView.at(0);
    void [raw, asStr];
  }
}

export async function verifyReaderTyping(): Promise<void> {
  // Without requestedSchema, readParquetRows returns Record<string, unknown>[] and rejects unchecked <T>.
  const untypedRows = await readParquetRows("events.parquet");
  const _checkUntyped: Record<string, unknown>[] = untypedRows;
  void _checkUntyped;

  // @ts-expect-error readParquetRows no longer accepts unchecked arbitrary type parameter
  await readParquetRows<number>("events.parquet");
  // @ts-expect-error readParquetRows no longer accepts unchecked object assertion
  await readParquetRows<{ nonexistent: boolean }>("events.parquet");

  // Generic wrappers over MaterializeOptions preserve exact typed output inference.
  function convertBatch<const M extends p.MaterializeOptions>(
    b: ColumnBatch<typeof events>,
    opts: M,
  ) {
    return b.toRows(opts);
  }
  function readWithModes<const M extends p.MaterializeOptions>(opts: M) {
    return readParquetRows("events.parquet", {
      requestedSchema: events,
      ...opts,
    });
  }
  const _wrappedRead = await readWithModes({ int64: "string" });
  const _wrappedReadId: string = _wrappedRead[0]!.id;
  void [convertBatch, _wrappedReadId];

  // AsyncReadSource requires readAt + (byteLength OR readSuffix); factories expose stronger return types.
  // @ts-expect-error AsyncReadSource requires byteLength or readSuffix
  const _badSource: AsyncReadSource = {
    async readAt() {
      return new Uint8Array();
    },
  };
  class CustomSized implements SizedReadSource {
    readonly byteLength = 16;
    async readAt(): Promise<Uint8Array> {
      return new Uint8Array();
    }
  }
  class CustomSuffix implements SuffixReadSource {
    async readAt(): Promise<Uint8Array> {
      return new Uint8Array();
    }
    async readSuffix(): Promise<SuffixReadResult> {
      return { fileSize: 16, data: new Uint8Array() };
    }
  }
  const _sizedOk: AsyncReadSource = new CustomSized();
  const _suffixOk: AsyncReadSource = new CustomSuffix();
  const httpSrc: HttpSource = createHttpSource("https://example.test/a.parquet");
  const _httpSuffix: Promise<SuffixReadResult> = httpSrc.readSuffix(100);
  const bufSrc: AsyncBufferSource = createAsyncBufferSource({
    byteLength: 16,
    slice: () => new Uint8Array(4),
  });
  const _bufSize: number = bufSrc.byteLength;
  const _bufSuffix: Promise<SuffixReadResult> = bufSrc.readSuffix(100);
  void [_badSource, _sizedOk, _suffixOk, _httpSuffix, _bufSize, _bufSuffix];

  // FilterExpr is opaque and cannot be forged with a plain object literal.
  // @ts-expect-error forged FilterExpr object literal must be rejected
  const _forgedExpr: FilterExpr = { __par1Filter: true, op: "cond" };
  // FilterObject rejects bogus operator keys, arrays, and FilterExpr in column positions.
  // @ts-expect-error unknown operator key on column condition
  const _badOpKey: FilterInput = { id: { $gteee: 2 } };
  // @ts-expect-error array on column condition
  const _badColArr: FilterInput = { id: [{ id: 1 }] };
  // @ts-expect-error FilterExpr on column condition
  const _badColExpr: FilterInput = { id: col("id").eq(1) };
  // @ts-expect-error unknown operator mixed with $or
  const _badMixedOp: FilterInput = { id: { $gteee: 2 }, $or: [{ city: "Seoul" }] };
  const _goodMixedObj: FilterInput = { id: { $gte: 10 }, $or: [{ city: "Seoul" }] };
  void [_forgedExpr, _badOpKey, _badColArr, _badColExpr, _badMixedOp, _goodMixedObj];

  // With requestedSchema, row types reflect schema + materialization options automatically.
  const typedRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
    int64: "number",
    timestamps: "date",
    decimal: "bigint",
    uuid: "bytes",
  });
  const _tId: number = typedRows[0]!.id;
  const _tDate: Date = typedRows[0]!.createdAt;
  const _tDec: bigint = typedRows[0]!.price;
  const _tUid: Uint8Array = typedRows[0]!.uid;
  const _tEmb: Float32Array = typedRows[0]!.embedding;
  void [_tId, _tDate, _tDec, _tUid, _tEmb];

  // Optional / `| undefined` materialization modes must soundly include the default type.
  const maybeNum: "number" | undefined = Math.random() > 0.5 ? "number" : undefined;
  const condRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
    int64: maybeNum,
  });
  const _condId: number | bigint = condRows[0]!.id;
  // @ts-expect-error when int64 can be undefined at runtime, id may be bigint and cannot narrow to number
  const _unsoundCondId: number = condRows[0]!.id;
  void [_condId, _unsoundCondId];

  const explicitUndefRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
    int64: undefined,
  });
  const _undefId: bigint = explicitUndefRows[0]!.id;
  void _undefId;

  // schemaHint and requestedSchema are mutually exclusive at compile time and runtime.
  // @ts-expect-error schemaHint and requestedSchema cannot both be provided
  await openParquet("events.parquet", {
    schemaHint: events,
    requestedSchema: events,
  });

  // With columns projection alongside requestedSchema, falls back to Record<string, unknown>[].
  const projectedRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
    columns: ["id"],
  });
  const _projCheck: Record<string, unknown>[] = projectedRows;
  void _projCheck;

  // Default requestedSchema without MaterializeOptions keys must infer default types (never `never[]`).
  const defaultTypedRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
  });
  const _defId: bigint = defaultTypedRows[0]!.id;
  const _defTs: bigint = defaultTypedRows[0]!.createdAt;
  // @ts-expect-error default requestedSchema id is bigint, not number (must not silently collapse to never)
  const _badDefId: number = defaultTypedRows[0]!.id;
  void [_defId, _defTs, _badDefId];

  const batchSizedRows = await readParquetRows("events.parquet", {
    requestedSchema: events,
    batchSize: 100,
  });
  const _bsId: bigint = batchSizedRows[0]!.id;
  // @ts-expect-error requestedSchema + batchSize must infer bigint, not string
  const _badBsId: string = batchSizedRows[0]!.id;
  void [_bsId, _badBsId];

  // Mixed union where one branch has no MaterializeOptions keys must preserve both branches.
  const mixedUnionOpts =
    Math.random() > 0.5
      ? ({ requestedSchema: events, int64: "number" } as const)
      : ({ requestedSchema: events } as const);
  const mixedUnionRows = await readParquetRows("events.parquet", mixedUnionOpts);
  const _mixedId: number | bigint = mixedUnionRows[0]!.id;
  // @ts-expect-error mixed union includes default bigint branch and cannot narrow to number alone
  const _badMixedId: number = mixedUnionRows[0]!.id;
  void [_mixedId, _badMixedId];

  // Union of distinct option bags must distribute accurately across both readParquetRows and toRows/rows.
  const unionReadOpts =
    Math.random() > 0.5
      ? ({ requestedSchema: events, int64: "number" } as const)
      : ({ requestedSchema: events, timestamps: "date" } as const);
  const unionReadRows = await readParquetRows("events.parquet", unionReadOpts);
  const _uReadId: number | bigint = unionReadRows[0]!.id;
  const _uReadTs: bigint | Date = unionReadRows[0]!.createdAt;
  // @ts-expect-error union of int64:"number" | timestamps:"date" cannot narrow id to bigint alone
  const _badUReadId: bigint = unionReadRows[0]!.id;
  void [_uReadId, _uReadTs, _badUReadId];

  // Typed openParquet -> scan -> ColumnBatch<typeof events> (covariant with ColumnBatch).
  const typedFile = await openParquet("events.parquet", { requestedSchema: events });
  const typedScan = typedFile.scan();
  const batch = await typedScan.nextBatch();
  // @ts-expect-error ParquetScan uses nextBatch() rather than next()
  await typedScan.next();
  if (batch !== null) {
    const _asPlainBatch: ColumnBatch = batch;
    const _sliced: ColumnBatch<typeof events> = batch.slice(0, 1);
    const objs = _sliced.toRows({ timestamps: "date" });
    const _rowDate: Date = objs[0]!.createdAt;
    const optBag: { int64?: "number" } = {};
    const optObjs = _sliced.toRows(optBag);
    // @ts-expect-error optional int64 property may be omitted, so id can be bigint
    const _unsoundOptId: number = optObjs[0]!.id;

    // Optional MaterializeOptions bag compiles cleanly with union-wide field types.
    const matVar: MaterializeOptions = {};
    const optMat: MaterializeOptions | undefined = Math.random() > 0.5 ? matVar : undefined;
    const matObjs = _sliced.toRows(matVar);
    const optMatObjs = _sliced.toRows(optMat);
    const _matId: bigint | number | string = matObjs[0]!.id;
    const _optMatId: bigint | number | string = optMatObjs[0]!.id;
    void [_matId, _optMatId];

    // Optional options argument (`options?: { int64: "number" }`) must include default bigint when undefined.
    const convertOptional = (
      b: ColumnBatch<typeof events>,
      options?: { readonly int64: "number" },
    ) => b.toRows(options);
    const maybeRows = convertOptional(_sliced);
    const _maybeId: number | bigint = maybeRows[0]!.id;
    // @ts-expect-error omitted/undefined options returns bigint at runtime
    const _unsoundMaybeId: number = maybeRows[0]!.id;

    const convertOptionalIter = (
      b: ColumnBatch<typeof events>,
      options?: { readonly int64: "number" },
    ) => b.rows(options);
    const firstIterRow = convertOptionalIter(_sliced).next();
    if (!firstIterRow.done) {
      const _iterMaybeId: number | bigint = firstIterRow.value.id;
      // @ts-expect-error rows(options) with undefined options returns bigint at runtime
      const _unsoundIterId: number = firstIterRow.value.id;
      void [_iterMaybeId, _unsoundIterId];
    }

    // Union of two distinct materialization option objects must distribute.
    const unionMatOpts =
      Math.random() > 0.5
        ? ({ int64: "number" } as const)
        : ({ timestamps: "date" } as const);
    const unionObjs = _sliced.toRows(unionMatOpts);
    const _unionObjId: number | bigint = unionObjs[0]!.id;
    const _unionObjTs: bigint | Date = unionObjs[0]!.createdAt;
    // @ts-expect-error union options cannot narrow id to bigint alone
    const _badUnionObjId: bigint = unionObjs[0]!.id;

    // @ts-expect-error batch.toObjects was renamed to batch.toRows
    const _noToObjects = batch.toObjects;
    void _noToObjects;
    const _wrappedBatchId: string = convertBatch(_sliced, { int64: "string" })[0]!.id;
    void _wrappedBatchId;
    // @ts-expect-error batch.toRows rejects unchecked arbitrary type parameter
    batch.toRows<number>();
    // @ts-expect-error batch.toRows rejects explicit mode generic with omitted runtime options
    _sliced.toRows<{ int64: "number" }>();
    // @ts-expect-error batch.rows rejects explicit mode generic with omitted runtime options
    _sliced.rows<{ int64: "number" }>();

    // Plain wrapper or spread copy of ColumnBatch must be rejected by ColumnBatch brand.
    // @ts-expect-error unbranded ColumnBatch wrapper lacks private ColumnBatchBrand
    const _fakeBatch: ColumnBatch = {
      numRows: batch.numRows,
      numColumns: batch.numColumns,
      schema: batch.schema,
      column: batch.column.bind(batch),
      columns: batch.columns.bind(batch),
      rows: batch.rows.bind(batch),
      toRows: batch.toRows.bind(batch),
      slice: batch.slice.bind(batch),
    };
    // @ts-expect-error spread copy drops private ColumnBatchBrand and must not type-check as ColumnBatch
    const _spreadBatch: ColumnBatch = { ...batch };
    void [
      _asPlainBatch,
      _rowDate,
      _unsoundOptId,
      _maybeId,
      _unsoundMaybeId,
      _unionObjId,
      _unionObjTs,
      _badUnionObjId,
      _fakeBatch,
      _spreadBatch,
    ];
  }

  // Projected scan drops TypedSchema back to plain Schema so batch.schema never lies about omitted columns.
  const projectedBatch = await typedFile.scan({ columns: ["id"] }).nextBatch();
  if (projectedBatch !== null) {
    const _projRow: Record<string, unknown>[] = projectedBatch.toRows();
    void _projRow;
  }

  const typedBatches = await readParquet("events.parquet", { requestedSchema: events });
  const _bId: bigint = typedBatches[0]!.toRows()[0]!.id;
  void _bId;

  const syncFile = openParquetSync(new Uint8Array(0));
  const syncScan = syncFile.scan();
  const _syncBatch: ColumnBatch | null = syncScan.nextBatch();
  // @ts-expect-error SyncParquetScan uses nextBatch() rather than next()
  syncScan.next();
  void _syncBatch;

  // Spreading a TypedSchema strips TypedSchemaBrand and demotes back to untyped Schema.
  const spreadEvents = { ...events, fields: events.fields.slice(0, 1) };
  const spreadRows = await readParquetRows("events.parquet", {
    requestedSchema: spreadEvents,
  });
  const _spreadUntyped: Record<string, unknown>[] = spreadRows;
  // @ts-expect-error spread copy drops TypedSchemaBrand so id must not narrow to bigint
  const _spreadBadId: bigint = spreadRows[0]!.id;
  void [_spreadUntyped, _spreadBadId];

  // Normalized schema properties on File and ColumnBatch strip arbitrary extra keys.
  const augmentedSchema = Object.assign(schema({ id: p.int32() }), { extra: "nope" as const });
  const augFile = await openParquet("events.parquet", { requestedSchema: augmentedSchema });
  // @ts-expect-error ParquetFile.schema normalizes TypedSchema and strips extra properties
  const _augFileExtra: string = augFile.schema.extra;
  const augBatch = await augFile.scan().nextBatch();
  if (augBatch !== null) {
    // @ts-expect-error ColumnBatch.schema normalizes TypedSchema and strips extra properties
    const _augBatchExtra: string = augBatch.schema.extra;
    void _augBatchExtra;
  }
  const augSyncFile = openParquetSync(new Uint8Array(0), { requestedSchema: augmentedSchema });
  // @ts-expect-error SyncParquetFile.schema normalizes TypedSchema and strips extra properties
  const _augSyncExtra: string = augSyncFile.schema.extra;
  void [_augFileExtra, _augSyncExtra];

  // FilterObject / FilterOperatorObject reject explicit undefined values and invalid logical operators.
  // @ts-expect-error explicit undefined column condition is rejected at runtime and compile time
  const _badFilterCol: FilterObject = { id: undefined };
  // @ts-expect-error explicit undefined operator value is rejected
  const _badFilterOp: FilterOperatorObject = { $eq: undefined };
  // @ts-expect-error explicit undefined $gte is rejected
  const _badFilterGte: FilterOperatorObject = { $gte: undefined };
  // @ts-expect-error explicit undefined $orNull is rejected
  const _badFilterOrNull: FilterOperatorObject = { $orNull: undefined, $eq: 1 };
  // @ts-expect-error explicit undefined $and is rejected
  const _badFilterAnd: FilterObject = { $and: undefined };
  // @ts-expect-error explicit undefined $or is rejected
  const _badFilterOr: FilterObject = { $or: undefined };
  // @ts-expect-error explicit undefined $not is rejected
  const _badFilterNot: FilterObject = { $not: undefined };
  // @ts-expect-error invalid $or scalar is rejected
  const _badFilterOrBool: FilterObject = { $or: true };
  // @ts-expect-error invalid $and scalar is rejected
  const _badFilterAndNum: FilterObject = { $and: 1 };
  // @ts-expect-error invalid $not scalar is rejected
  const _badFilterNotStr: FilterObject = { $not: "wrong" };
  // @ts-expect-error invalid mixed $or scalar is rejected
  const _badFilterMixedOr: FilterObject = { id: 1, $or: 3 };
  void [
    _badFilterCol,
    _badFilterOp,
    _badFilterGte,
    _badFilterOrNull,
    _badFilterAnd,
    _badFilterOr,
    _badFilterNot,
    _badFilterOrBool,
    _badFilterAndNum,
    _badFilterNotStr,
    _badFilterMixedOr,
  ];

  openParquetSync(new Uint8Array(0), {
    // @ts-expect-error SyncOpenOptions must reject AbortSignal
    signal: new AbortController().signal,
  });
  readMetadataSync(new Uint8Array(0), {
    // @ts-expect-error SyncOpenOptions must reject AbortSignal
    signal: new AbortController().signal,
  });
  syncFile.scan({
    // @ts-expect-error SyncScanOptions must reject AbortSignal
    signal: new AbortController().signal,
  });

  // Geospatial metadata statistics and bboxIntersects filter typing.
  const meta = readMetadataSync(new Uint8Array(0));
  const geoStats: GeospatialStatistics | undefined = meta.rowGroups[0]?.columns?.[0]?.geospatialStatistics;
  const statsBbox: BoundingBox | null | undefined = geoStats?.bbox;
  const statsTypes: readonly number[] | null | undefined = geoStats?.geospatialTypes;
  const box2d: BoundingBox = { xmin: 0, xmax: 10, ymin: 0, ymax: 10 };
  const box4d: BoundingBox = { xmin: 0, xmax: 10, ymin: 0, ymax: 10, zmin: 1, zmax: 5, mmin: 0, mmax: 1 };
  const bboxExpr: FilterExpr = col("geom").bboxIntersects(box2d).orNull();
  const bboxObj: FilterInput = { geom: { $bboxIntersects: box4d, $orNull: true } };
  // @ts-expect-error BoundingBox requires ymax
  const _badBboxMissing: BoundingBox = { xmin: 0, xmax: 10, ymin: 0 };
  // @ts-expect-error explicit undefined $bboxIntersects is rejected
  const _badBboxUndef: FilterOperatorObject = { $bboxIntersects: undefined };
  void [statsBbox, statsTypes, bboxExpr, bboxObj, _badBboxMissing, _badBboxUndef];
}
