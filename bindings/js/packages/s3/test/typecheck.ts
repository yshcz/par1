import { S3Client } from "@aws-sdk/client-s3";
import { p } from "@par1/par1";
import type { AsyncReadSource } from "@par1/par1/reader";
import type { AsyncWriteSink } from "@par1/par1/writer";
import {
  DEFAULT_MAX_CONCURRENCY,
  DEFAULT_PART_SIZE,
  createSink,
  createSource,
  parseUri,
  s3,
  type S3ClientLike,
  type S3ParsedUri,
  type S3PutResult,
  type S3ReadSource,
  type S3WriteSink,
  // @ts-expect-error internal S3SourceOptionsBase is no longer publicly exported
  type S3SourceOptionsBase as _InternalS3SourceBase,
  // @ts-expect-error internal S3SinkOptionsBase is no longer publicly exported
  type S3SinkOptionsBase as _InternalS3SinkBase,
} from "../ts/index.js";
import * as s3Ns from "../ts/index.js";

const client = new S3Client({ region: "us-east-1" });

// Real AWS SDK v3 S3Client must satisfy S3ClientLike under strict + exactOptionalPropertyTypes.
const clientLike: S3ClientLike = client;
void clientLike;

const parsedFromStr: S3ParsedUri = s3.parseUri("s3://my-bucket/events/2026.parquet");
const parsedDirect: S3ParsedUri = parseUri("s3://my-bucket/t/ts=2024-01-01 00%3A00%3A00/part-0.parquet");
const parsedFromNs: S3ParsedUri = s3Ns.parseUri("s3://my-bucket/events/2026.parquet");
const _bucket: string = parsedFromStr.bucket;
const _key: string = parsedDirect.key;
const _defaults: [number, number] = [DEFAULT_PART_SIZE, DEFAULT_MAX_CONCURRENCY];
void [_bucket, _key, _defaults, parsedFromNs];

// @ts-expect-error parseUri accepts string only so S3 keys stay verbatim without URL normalization
s3.parseUri(new URL("s3://my-bucket/events/2026.parquet"));

const events = p.schema({
  id: p.int64(),
  city: p.string().nullable(),
});

// Location forms: explicit bucket/key and s3:// URI.
const sourceByBucket: AsyncReadSource = s3.createSource({
  client,
  bucket: "my-bucket",
  key: "events/2026.parquet",
  byteLength: 4096,
  hints: "remote",
  ifMatch: '"etag-1"',
  versionId: "v1",
  expectedBucketOwner: "123456789012",
  requestPayer: "requester",
});

const sourceByUri: S3ReadSource = createSource({
  client,
  uri: "s3://my-bucket/events/2026.parquet",
  pinETag: true,
});
const _s3AsAsync: AsyncReadSource = sourceByUri;
const _s3Suffix = sourceByUri.readSuffix(100);
void [_s3AsAsync, _s3Suffix];

const sinkByUri: S3WriteSink = s3.createSink({
  client,
  uri: "s3://my-bucket/events/out.parquet",
  partSize: 8 * 1024 * 1024,
  maxConcurrency: 4,
  contentType: "application/vnd.apache.parquet",
  cacheControl: "no-store",
  metadata: { source: "par1" },
  storageClass: "INTELLIGENT_TIERING",
  serverSideEncryption: "aws:kms",
  sseKmsKeyId: "arn:aws:kms:us-east-1:123456789012:key/demo",
  tagging: "env=prod",
  expectedBucketOwner: "123456789012",
  requestPayer: "requester",
});

const asAsyncSink: AsyncWriteSink = sinkByUri;
const _res: S3PutResult | null = sinkByUri.result;
const _sinkWrite: Promise<void> = sinkByUri.write(new Uint8Array(0));
const _sinkClose: Promise<void> = sinkByUri.close();
const _sinkAbort: Promise<void> = sinkByUri.abort();
void [asAsyncSink, _res, _sinkWrite, _sinkClose, _sinkAbort];

async function checkPar1Integration(): Promise<void> {
  const rows = await p.readParquetRows(sourceByUri, {
    requestedSchema: events,
    columns: undefined,
  });
  const _firstId: bigint = rows[0]!.id;
  const _firstCity: string | null = rows[0]!.city;
  void [_firstId, _firstCity];

  await p.writeParquet(sinkByUri, events, rows);

  await using file = await p.openParquet(sourceByBucket, { requestedSchema: events });
  await p.withParquetWriter(
    createSink({ client, bucket: "my-bucket", key: "events/copy.parquet" }),
    file.schema,
    async (writer) => {
      for await (const batch of file.scan()) {
        await writer.writeBatch(batch);
      }
    },
  );
}
void checkPar1Integration;

// Negative checks: uri and bucket/key must be mutually exclusive.
s3.createSource(
  // @ts-expect-error uri cannot be combined with bucket/key
  { client, uri: "s3://b/k", bucket: "b", key: "k" },
);

s3.createSink(
  // @ts-expect-error bucket requires key
  { client, bucket: "b" },
);

createSink(
  // @ts-expect-error uri accepts string only
  { client, uri: new URL("s3://b/k") },
);

createSink(
  // @ts-expect-error invalid storageClass must be rejected by AWS SDK union type
  { client, uri: "s3://b/k", storageClass: "NOT_A_STORAGE_CLASS" },
);
