import { S3Client } from "@aws-sdk/client-s3";
import { p } from "@par1/par1";
import type { AsyncReadSource } from "@par1/par1/reader";
import {
  createSource,
  parseUri,
  s3,
  type S3ClientLike,
  type S3ParsedUri,
  type S3ReadSource,
  // @ts-expect-error internal S3SourceOptionsBase is no longer publicly exported
  type S3SourceOptionsBase as _InternalS3SourceBase,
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
void [_bucket, _key, parsedFromNs];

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
void [_s3AsAsync, _s3Suffix, sourceByBucket];

async function checkPar1Integration(): Promise<void> {
  const rows = await p.readParquetRows(sourceByUri, {
    requestedSchema: events,
    columns: undefined,
  });
  const _firstId: bigint = rows[0]!.id;
  const _firstCity: string | null = rows[0]!.city;
  void [_firstId, _firstCity];
}
void checkPar1Integration;

// Negative checks: uri and bucket/key must be mutually exclusive.
s3.createSource(
  // @ts-expect-error uri cannot be combined with bucket/key
  { client, uri: "s3://b/k", bucket: "b", key: "k" },
);
