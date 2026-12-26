export { DEFAULT_MAX_CONCURRENCY, DEFAULT_PART_SIZE, createSink } from "./sink.js";
export { createSource } from "./source.js";
export { parseUri } from "./uri.js";
export type {
  AsyncReadSource,
  AsyncWriteSink,
  IoHints,
  ReadSourceBase,
  S3ClientLike,
  S3ObjectLocation,
  S3ParsedUri,
  S3PutResult,
  S3ReadSource,
  S3SinkOptions,
  S3SourceOptions,
  S3WriteSink,
  SizedReadSource,
  SuffixReadSource,
} from "./types.js";
