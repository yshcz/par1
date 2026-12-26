import {
  isReaderAvailable,
  openParquet,
  openParquetSync,
  p,
  readMetadata,
  readMetadataSync,
  readParquet,
  readParquetRows,
  // @ts-expect-error writer-only AsyncWriteSink must not be exported from @par1/reader
  type AsyncWriteSink as _NoWriteSink,
  // @ts-expect-error writer-only StatisticsLevel must not be exported from @par1/reader
  type StatisticsLevel as _NoStats,
  // @ts-expect-error writer-only DataPageVersion must not be exported from @par1/reader
  type DataPageVersion as _NoPageVersion,
  // @ts-expect-error writer-only CompressionCodec must not be exported from @par1/reader
  type CompressionCodec as _NoCompCodec,
  type AsyncReadSource,
  type ColumnBatch,
  type FileMetadata,
  type ScanMetrics,
} from "../ts/index.js";

const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
});

type EventRow = p.infer<typeof events>;
type EventDateRow = p.output<typeof events, { int64: "number"; timestamps: "date" }>;

// @ts-expect-error @par1/reader namespace excludes writer functions
const _noWrite = p.writeParquet;
// @ts-expect-error @par1/reader namespace excludes createParquetWriter
const _noCreateWriter = p.createParquetWriter;
void [_noWrite, _noCreateWriter];

export async function checkReaderTypes(
  buf: Uint8Array,
  blob: Blob,
  source: AsyncReadSource,
): Promise<{
  available: boolean;
  meta: FileMetadata;
  rows: EventRow[];
  dated: EventDateRow[];
  batches: readonly ColumnBatch<typeof events>[];
  metrics: ScanMetrics;
}> {
  const available = isReaderAvailable();
  const meta = readMetadataSync(buf);
  const remoteMeta = await readMetadata(source);
  const blobRows = await readParquetRows(blob, { requestedSchema: events });
  void [remoteMeta, blobRows];
  const rows = await readParquetRows(buf, { requestedSchema: events });
  const dated = await readParquetRows(source, {
    requestedSchema: events,
    int64: "number",
    timestamps: "date",
  });
  const batches = await readParquet(buf, { requestedSchema: events });
  await using file = await openParquet(source, { requestedSchema: events });
  const scan = file.scan();
  const metrics = scan.metrics();
  await scan.close();
  using syncFile = openParquetSync(buf, { requestedSchema: events });
  void syncFile;
  return { available, meta, rows, dated, batches, metrics };
}
