import type {
  RequestPayer,
  ServerSideEncryption,
  StorageClass,
} from "@aws-sdk/client-s3";
import type {
  AsyncReadSource,
  AsyncWriteSink,
  IoHints,
  ReadSourceBase,
  SizedReadSource,
  SuffixReadSource,
} from "@par1/core";

/**
 * Minimal AWS SDK v3 S3 client contract required by `@par1/s3`.
 *
 * Any `@aws-sdk/client-s3` `S3Client` instance satisfies this interface, as do
 * thin wrappers or test doubles that implement `send()`.
 */
export interface S3ClientLike {
  send(
    command: any,
    options?: { readonly abortSignal?: AbortSignal },
  ): Promise<any>;
}

/** Bucket and object key extracted from an `s3://` URI. */
export interface S3ParsedUri {
  /** Target S3 bucket name. */
  readonly bucket: string;
  /** Target object key without a leading slash. */
  readonly key: string;
}

/**
 * Identifies one S3 object either by explicit `bucket` and `key` or by an
 * `s3://bucket/key` URI. The two forms are mutually exclusive.
 */
export type S3ObjectLocation =
  | {
      /** Target S3 bucket name. */
      readonly bucket: string;
      /** Target object key. */
      readonly key: string;
      readonly uri?: undefined;
    }
  | {
      /** S3 object URI in `s3://bucket/key` form (key is treated verbatim, without percent-decoding). */
      readonly uri: string;
      readonly bucket?: undefined;
      readonly key?: undefined;
    };

/** Base options shared by `s3.createSource` before choosing bucket/key or URI. */
interface S3SourceOptionsBase {
  /** AWS SDK v3 `S3Client` (or compatible wrapper) owned by the caller. */
  readonly client: S3ClientLike;
  /**
   * Known object size in bytes. Supplying a known length skips suffix probing
   * and `HeadObject` size discovery during open.
   */
  readonly byteLength?: number | undefined;
  /** Scheduling hints for scans of this source. Defaults to `"remote"`. */
  readonly hints?: IoHints | undefined;
  /**
   * Restricts every request to an object matching this ETag (`If-Match`).
   * Useful when opening an object discovered through `ListObjectsV2` or
   * `HeadObject`.
   */
  readonly ifMatch?: string | undefined;
  /**
   * Captures the ETag returned by the first S3 response and sends it as
   * `If-Match` on subsequent requests through this source, preventing torn
   * reads if the key is overwritten mid-scan. Ignored when `ifMatch` is
   * already specified. Defaults to `true` unless `versionId` is set (since a
   * specific object version is immutable); pass `false` to opt out.
   */
  readonly pinETag?: boolean | undefined;
  /** Reads a specific S3 object version when bucket versioning is enabled. */
  readonly versionId?: string | undefined;
  /** Expected AWS account ID of the bucket owner. */
  readonly expectedBucketOwner?: string | undefined;
  /** Confirms requester-pays billing when reading from a requester-pays bucket. */
  readonly requestPayer?: RequestPayer | undefined;
}

/** Options for {@link createSource}. */
export type S3SourceOptions = S3SourceOptionsBase & S3ObjectLocation;

/**
 * Random-access S3 read source returned by {@link createSource}. Always supports
 * `readSuffix()` in addition to `readAt()`, with optional upfront `byteLength`.
 */
export interface S3ReadSource extends SuffixReadSource {}

/** Object metadata returned by S3 once an upload completes. */
export interface S3PutResult {
  /** Entity tag assigned by S3, when present in the response. */
  readonly etag?: string | undefined;
  /** Object version ID assigned by S3 when bucket versioning is enabled. */
  readonly versionId?: string | undefined;
}

/** Base options shared by `s3.createSink` before choosing bucket/key or URI. */
interface S3SinkOptionsBase {
  /** AWS SDK v3 `S3Client` (or compatible wrapper) owned by the caller. */
  readonly client: S3ClientLike;
  /**
   * Fixed byte length for each non-final multipart upload part, and the
   * threshold below which the entire object is uploaded in a single
   * `PutObject` request.
   *
   * Defaults to 10 MiB (`DEFAULT_PART_SIZE`). AWS S3 requires every non-final
   * part to be at least 5 MiB (`5 * 1024 * 1024`), and stores such as
   * Cloudflare R2 require all non-final parts to share the same byte length.
   */
  readonly partSize?: number | undefined;
  /**
   * Maximum number of multipart `UploadPart` requests allowed in flight at the
   * same time. Defaults to `DEFAULT_MAX_CONCURRENCY` (`8`).
   */
  readonly maxConcurrency?: number | undefined;
  /**
   * Cancels in-flight upload requests. Cleanup `AbortMultipartUpload` calls
   * triggered by `abort()` ignore this signal so incomplete uploads can still
   * be discarded after cancellation.
   */
  readonly signal?: AbortSignal | undefined;
  /** MIME type recorded on the uploaded object (for example `"application/vnd.apache.parquet"`). */
  readonly contentType?: string | undefined;
  /** `Cache-Control` header recorded on the uploaded object. */
  readonly cacheControl?: string | undefined;
  /** User-defined metadata entries attached to the uploaded object. */
  readonly metadata?: Readonly<Record<string, string>> | undefined;
  /** S3 storage class applied to the uploaded object. */
  readonly storageClass?: StorageClass | undefined;
  /** Server-side encryption algorithm applied to the uploaded object. */
  readonly serverSideEncryption?: ServerSideEncryption | undefined;
  /** AWS KMS key ID or ARN used when `serverSideEncryption` is `"aws:kms"`. */
  readonly sseKmsKeyId?: string | undefined;
  /** URL-encoded tag set applied to the uploaded object (for example `"env=prod&team=data"`). */
  readonly tagging?: string | undefined;
  /** Expected AWS account ID of the bucket owner. */
  readonly expectedBucketOwner?: string | undefined;
  /** Confirms requester-pays billing when writing to a requester-pays bucket. */
  readonly requestPayer?: RequestPayer | undefined;
}

/** Options for {@link createSink}. */
export type S3SinkOptions = S3SinkOptionsBase & S3ObjectLocation;

/**
 * Streaming S3 byte sink returned by {@link createSink}. Pass it directly to
 * `writeParquet()`, `createParquetWriter()`, or `withParquetWriter()`.
 *
 * Objects up to `partSize` stay buffered and upload in one `PutObject` request
 * on `close()`. Larger objects switch automatically to a multipart upload with
 * bounded concurrency and abort incomplete parts on failure or cancellation.
 */
export interface S3WriteSink extends AsyncWriteSink {
  /**
   * Upload result populated after `close()` succeeds, or `null` beforehand or
   * after failure or abort.
   */
  readonly result: S3PutResult | null;
  write(chunk: Uint8Array): Promise<void>;
  close(): Promise<void>;
  abort(reason?: unknown): Promise<void>;
}

export type {
  AsyncReadSource,
  AsyncWriteSink,
  IoHints,
  ReadSourceBase,
  SizedReadSource,
  SuffixReadSource,
};
