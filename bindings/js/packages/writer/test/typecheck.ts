import { openParquet, openParquetSync, readParquet } from "@par1/reader";
import {
  createParquetWriter,
  isWriterAvailable,
  p,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
  // @ts-expect-error reader-only AsyncReadSource must not be exported from @par1/writer
  type AsyncReadSource as _NoReadSource,
  // @ts-expect-error reader-only ScanMetrics must not be exported from @par1/writer
  type ScanMetrics as _NoScanMetrics,
  // @ts-expect-error reader-only FileMetadata must not be exported from @par1/writer
  type FileMetadata as _NoFileMeta,
  // @ts-expect-error reader-only FooterMode must not be exported from @par1/writer
  type FooterMode as _NoFooterMode,
  type AsyncWriteSink,
  type ColumnBatch,
  type CompressionCodec,
  type StatisticsLevel,
} from "../ts/index.js";

const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
  ts: p.timestamp("microsecond", "UTC"),
});

type EventInput = p.input<typeof events>;

// @ts-expect-error @par1/writer namespace excludes reader functions
const _noOpen = p.openParquet;
// @ts-expect-error @par1/writer namespace excludes readParquet
const _noRead = p.readParquet;
// @ts-expect-error stream sink adapter is internal (pass WritableStream directly)
const _noStreamSink = p.getStreamSink;
void [_noOpen, _noRead, _noStreamSink];

export async function checkWriterAndInteropTypes(
  sink: AsyncWriteSink,
  rows: readonly EventInput[],
  compression: CompressionCodec,
  statistics: StatisticsLevel,
): Promise<{ available: boolean; buf: Uint8Array; batch: ColumnBatch<typeof events> | null }> {
  const available = isWriterAvailable();
  const syncBuf = writeParquetToBufferSync(events, rows, { compression, statistics });
  const asyncBuf = await writeParquetToBuffer(events, rows);
  await writeParquet(sink, events, rows);
  await withParquetWriter(sink, events, async (w) => {
    await w.writeRows(rows);
  });
  await using writer = await createParquetWriter(sink, events);
  await writer.writeRows(rows);

  // Zero-cast cross-package interop: @par1/reader outputs flow directly into @par1/writer.
  const batches = await readParquet(syncBuf, { requestedSchema: events });
  await writeParquetToBuffer(events, batches);
  await using asyncFile = await openParquet(asyncBuf, { requestedSchema: events });
  await writeParquet(sink, asyncFile.schema, asyncFile.scan());
  using syncFile = openParquetSync(syncBuf, { requestedSchema: events });
  writeParquetToBufferSync(syncFile.schema, syncFile.scan());

  return { available, buf: syncBuf, batch: batches[0] ?? null };
}
