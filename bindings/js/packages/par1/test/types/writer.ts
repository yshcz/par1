/**
 * Compile-time verification for writer APIs: per-column option keys, strict
 * TypedArray checking, batch/scan/mixed iterable pass-through, buffer return
 * types (`ReturnType<Uint8Array["slice"]>`), plain schema fallbacks, and
 * sync/buffer option exclusions.
 */
import {
  createParquetWriter,
  openParquet,
  openParquetSync,
  p,
  readParquet,
  readParquetRows,
  schema,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
  type BatchInput,
  type ColumnsInput,
  type RowInput,
  type Schema,
  type SyncWriteDataInput,
  type WriteDataInput,
} from "../../ts/index.js";
import {
  isWriterAvailable,
  version as writerVersion,
  type BatchInput as WriterBatchInput,
  type ColumnBatch as WriterColumnBatch,
  type ColumnView as WriterColumnView,
  type InferWriteRow as WriterInferWriteRow,
  type PrimitiveColumnView as WriterPrimitiveColumnView,
  type RowInput as WriterRowInput,
} from "../../ts/writer/index.js";
import { isReaderAvailable, version as readerVersion } from "../../ts/reader/index.js";
import { events, validRow } from "./shared.js";

export async function verifyWriterTyping(): Promise<void> {
  const sink = { write: (_chunk: Uint8Array) => {} };

  const _avail: boolean = isWriterAvailable() && isReaderAvailable();
  const _ver: string = writerVersion() + readerVersion();
  type _WriterSubpathBatch = [
    WriterColumnBatch,
    WriterColumnView,
    WriterPrimitiveColumnView,
    WriterBatchInput,
    WriterRowInput<typeof events>,
    WriterInferWriteRow<typeof events>,
    BatchInput,
    RowInput<typeof events>,
  ];
  const _subpathBatchMarker: _WriterSubpathBatch | null = null;
  void [_avail, _ver, _subpathBatchMarker];

  const writer = await createParquetWriter(sink, events, {
    compression: "zstd",
    columns: {
      id: { bloomFilter: { fpp: 0.01 } },
      city: { dictionary: true },
      "nested.code": { compression: "zstd" },
      "nested.inner.flag": { dictionary: false },
    },
  });

  await createParquetWriter(sink, events, {
    columns: {
      // @ts-expect-error typo in per-column option key must fail tsc
      citiy: { dictionary: true },
    },
  });

  await writer.writeColumns({
    id: new BigInt64Array([1n]),
    city: ["Seoul"],
    embedding: new Float32Array(4),
    nullableEmb: [[1, null, 3, 4]],
    labels: [["a", "b"]],
    attrs: [{ env: 1 }],
    createdAt: new BigInt64Array([1000n]),
    day: new Int32Array([1]),
    price: ["12.34"],
    uid: new Uint8Array(16),
    nested: [{ code: 200, inner: { flag: true } }],
  });

  // Strict per-column TypedArray checking: string, float16, and mismatched numeric TypedArrays must fail tsc.
  const strSchema = schema({
    name: p.string(),
    n: p.int32(),
    f16: p.float16(),
    vec: p.fixedList(p.float32(), 4),
    optVec: p.fixedList(p.float32().nullable(), 4),
  });
  await writeParquetToBuffer(strSchema, {
    // @ts-expect-error string column must reject Int32Array
    name: new Int32Array([42]),
    n: new Int32Array([1]),
    f16: new Uint16Array([0x3c00]),
    vec: new Float32Array(4),
    optVec: new Float32Array(4),
  });
  await writeParquetToBuffer(strSchema, {
    // @ts-expect-error string NullableColumnInput must reject Int32Array values
    name: { values: new Int32Array([42]), validity: [true] },
    n: new Int32Array([1]),
    f16: new Uint16Array([0x3c00]),
    vec: new Float32Array(4),
    optVec: new Float32Array(4),
  });
  await writeParquetToBuffer(strSchema, {
    name: ["ok"],
    // @ts-expect-error int32 column must reject Float32Array
    n: new Float32Array([1]),
    f16: new Uint16Array([0x3c00]),
    vec: new Float32Array(4),
    optVec: new Float32Array(4),
  });
  await writeParquetToBuffer(strSchema, {
    name: ["ok"],
    n: new Int32Array([1]),
    // @ts-expect-error float16 column must reject Int16Array (brand check on Float16ArrayLike)
    f16: new Int16Array([1]),
    vec: new Float32Array(4),
    optVec: new Float32Array(4),
  });
  await writeParquetToBuffer(strSchema, {
    name: ["ok"],
    n: new Int32Array([1]),
    f16: new Uint16Array([0x3c00]),
    // @ts-expect-error fixedList(float32, 4) column must reject Int32Array
    vec: new Int32Array(4),
    optVec: new Float32Array(4),
  });

  // Rows read from nullable fixedList(float32().nullable(), 4) round-trip cleanly back into writeRows.
  const roundtripRows = await readParquetRows("events.parquet", { requestedSchema: strSchema });
  await writeParquetToBuffer(strSchema, roundtripRows);

  // AsyncIterable rejects raw columnar maps at compile time so row vs column semantics are unambiguous.
  async function* badAsyncCols() {
    yield {
      name: ["a"],
      n: new Int32Array([1]),
      f16: new Uint16Array([0x3c00]),
      vec: new Float32Array(4),
      optVec: new Float32Array(4),
    };
  }
  // @ts-expect-error AsyncIterable<ColumnsInput> must be rejected; use withParquetWriter + writeColumns
  await writeParquetToBuffer(strSchema, badAsyncCols());

  async function* goodAsyncRows() {
    yield validRow;
  }
  await writeParquetToBuffer(events, goodAsyncRows());

  await writer.writeColumns({
    id: new BigInt64Array([1n]),
    // @ts-expect-error city column array elements must be string | null
    city: [123],
    embedding: new Float32Array(4),
    nullableEmb: [[1, null, 3, 4]],
    labels: [["a", "b"]],
    attrs: [{ env: 1 }],
    createdAt: new BigInt64Array([1000n]),
    day: new Int32Array([1]),
    price: ["12.34"],
    uid: new Uint8Array(16),
    nested: [{ code: 200, inner: { flag: true } }],
  });

  await writer.writeColumns({
    id: new BigInt64Array([1n]),
    city: ["Seoul"],
    embedding: new Float32Array(4),
    nullableEmb: [[1, null, 3, 4]],
    labels: [["a", "b"]],
    attrs: [{ env: 1 }],
    createdAt: new BigInt64Array([1000n]),
    day: new Int32Array([1]),
    price: ["12.34"],
    uid: new Uint8Array(16),
    nested: [{ code: 200, inner: { flag: true } }],
    // @ts-expect-error extra unknown column key must fail tsc
    extra: [1],
  });

  await writer.writeRows([validRow]);
  await writer.close();

  const scopedRes = await withParquetWriter(sink, strSchema, async (w) => {
    await w.writeColumns({
      name: ["a"],
      n: new Int32Array([1]),
      f16: new Uint16Array([0x3c00]),
      vec: new Float32Array(4),
      optVec: new Float32Array(4),
    });
  });
  const scopedWithOpts = await withParquetWriter(
    sink,
    strSchema,
    { compression: "zstd", columns: { name: { dictionary: true } } },
    async (w) => {
      await w.writeColumns({
        name: ["b"],
        n: new Int32Array([2]),
        f16: new Uint16Array([0x3c00]),
        vec: new Float32Array(4),
        optVec: new Float32Array(4),
      });
    },
  );
  const _scopedRows: number = scopedRes.numRows + scopedWithOpts.numRows;
  void _scopedRows;

  await writeParquetToBuffer(events, [validRow], {
    // @ts-expect-error BufferWriteOptions must reject chunkBytes
    chunkBytes: 1024,
  });
  writeParquetToBufferSync(events, [validRow], {
    // @ts-expect-error SyncWriteOptions must reject AbortSignal
    signal: new AbortController().signal,
  });
  writeParquetToBufferSync(events, [validRow], {
    // @ts-expect-error SyncWriteOptions must reject chunkBytes
    chunkBytes: 1024,
  });

  // Plain untyped Schema fallback must remain usable without TypedSchema wrapper,
  // and default `= Schema` type arguments work on all writer input aliases.
  type _DefaultWriterInputAliases = [
    ColumnsInput,
    RowInput,
    WriteDataInput,
    SyncWriteDataInput,
  ];
  const _defaultAliasesMarker: _DefaultWriterInputAliases | null = null;
  const plainSchema: Schema = {
    fields: [{ name: "x", type: { kind: "int32" }, nullable: false }],
  };
  writeParquetToBufferSync(plainSchema, { x: new Int32Array([1, 2]) });
  void _defaultAliasesMarker;

  // Plain schema subtype with extra properties must not claim those properties survive snapshotSchema().
  const taggedPlain = {
    fields: [{ name: "x", type: { kind: "int32" as const }, nullable: false }],
    versionTag: "v2" as const,
  };
  const taggedWriter = await createParquetWriter(sink, taggedPlain);
  // @ts-expect-error snapshotted plain writer.schema is Schema and does not preserve arbitrary extra keys
  const _missingTag: string = taggedWriter.schema.versionTag;
  const taggedFile = await openParquet("events.parquet", { requestedSchema: taggedPlain });
  // @ts-expect-error plain schema subtype must not match TypedSchema<any> overload
  const _missingFileTag: string = taggedFile.schema.versionTag;
  void [_missingTag, _missingFileTag];

  // Reader -> writer pass-through: File/Scan/Batch schemas, ColumnBatch[], SyncParquetScan, and mixed iterables.
  const typedFile = await openParquet("events.parquet", { requestedSchema: events });
  const batch = await typedFile.scan().nextBatch();
  await writeParquetToBuffer(events, typedFile.scan());
  await withParquetWriter(sink, typedFile.schema, async (w) => {
    await w.writeRows([validRow]);
  });
  if (batch !== null) {
    await withParquetWriter(sink, batch.schema, async (w) => {
      await w.writeRows([validRow]);
    });
  }

  const typedBatches = await readParquet("events.parquet", { requestedSchema: events });
  await writeParquet(sink, events, typedBatches);
  const _asyncBuf: Uint8Array<ArrayBuffer> = await writeParquetToBuffer(events, typedBatches);
  const _syncBuf: Uint8Array<ArrayBuffer> = writeParquetToBufferSync(events, typedBatches);
  const _subAsync: Uint8Array<ArrayBuffer> = _asyncBuf.subarray(4);
  const _subSync: Uint8Array<ArrayBuffer> = _syncBuf.subarray(4);
  const _asyncAb: ArrayBuffer = _asyncBuf.buffer;
  const _syncAb: ArrayBuffer = _syncBuf.buffer;
  const _asU8: Uint8Array = _asyncBuf;
  void [_subAsync, _subSync, _asyncAb, _syncAb, _asU8];

  const untypedBatches = await readParquet("events.parquet");
  await writeParquet(sink, events, untypedBatches);
  await writeParquetToBuffer(events, untypedBatches);
  writeParquetToBufferSync(events, untypedBatches);

  const syncFile = openParquetSync(new Uint8Array(0));
  await writeParquet(sink, events, syncFile.scan());
  await writeParquetToBuffer(events, syncFile.scan());
  writeParquetToBufferSync(events, syncFile.scan());

  const typedSyncFile = openParquetSync(new Uint8Array(0), { requestedSchema: events });
  await withParquetWriter(sink, typedSyncFile.schema, async (w) => {
    await w.writeRows([validRow]);
  });
  writeParquetToBufferSync(typedSyncFile.schema, typedSyncFile.scan());

  async function* mixedAsync() {
    if (batch !== null) yield batch;
    yield validRow;
  }
  function* mixedSync() {
    if (batch !== null) yield batch;
    yield validRow;
  }
  await writeParquet(sink, events, mixedAsync());
  await writeParquetToBuffer(events, mixedAsync());
  await writeParquet(sink, events, mixedSync());
  await writeParquetToBuffer(events, mixedSync());
  writeParquetToBufferSync(events, mixedSync());

  // Inline malformed row array must still fail compile-time checking under mixed WriteDataInput.
  // @ts-expect-error invalid row field type must still be rejected in array literal
  await writeParquetToBuffer(events, [{ ...validRow, city: 123 }]);
}
