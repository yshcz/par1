import type {
  AsyncWriteSink,
  ColumnBatch,
  ColumnView,
  FieldDef,
  InferWriteRow,
  NumericTypedArray,
  Schema,
  TypedSchema,
} from "@par1/core";

export type { AsyncWriteSink };

/**
 * Compression applied to encoded pages. `"lz4"` selects the raw LZ4 format.
 * Available codecs depend on the native build.
 */
export type CompressionCodec =
  | "uncompressed"
  | "snappy"
  | "gzip"
  | "brotli"
  | "lz4"
  | "lz4-raw"
  | "lz4-hadoop"
  | "zstd";

/**
 * Encoding for column values when dictionary encoding is disabled or falls back.
 * Valid choices depend on the column type.
 */
export type ColumnEncoding =
  | "plain"
  | "rle"
  | "delta-binary-packed"
  | "delta-length-byte-array"
  | "delta-byte-array"
  | "byte-stream-split";

/** Parquet data page format version. */
export type DataPageVersion = "v1" | "v2";

/**
 * Controls whether the writer records no statistics, column chunk statistics or
 * page-level statistics.
 */
export type StatisticsLevel = "none" | "chunk" | "page";

/**
 * Controls the space used by a Bloom filter for one column in each row group. Lower
 * false-positive rates require more space.
 */
export interface BloomFilterOptions {
  /** Target false-positive probability in `(0, 1)` (default `0.05`). */
  readonly fpp?: number | undefined;
  /** Expected distinct values in one row group. Defaults to 1,048,576. */
  readonly ndv?: number | undefined;
}

/**
 * Settings for a physical column. At the top level of {@link WriteOptions} they act
 * as defaults. The `columns` map overrides them for individual fields or groups.
 */
export interface ColumnWriteOptions {
  /** Page compression. Defaults to `"uncompressed"`. */
  readonly compression?: CompressionCodec | undefined;
  /**
   * Requires `compression` in the same options object. Only gzip, Brotli and
   * Zstandard accept a level.
   */
  readonly compressionLevel?: number | undefined;
  /** Fallback encoding for values stored outside a dictionary. */
  readonly encoding?: ColumnEncoding | undefined;
  /** Allows dictionary encoding where supported. Enabled by default. */
  readonly dictionary?: boolean | undefined;
  /** Dictionary byte limit before fallback. Defaults to 1 MiB. */
  readonly dictionaryPageBytes?: number | undefined;
  /** Target uncompressed data page size in bytes. Defaults to 1 MiB. */
  readonly dataPageBytes?: number | undefined;
  /** Maximum rows per data page. Defaults to 20,000 and must be positive. */
  readonly dataPageRows?: number | undefined;
  /** Data page format. Defaults to `"v1"`. */
  readonly dataPageVersion?: DataPageVersion | undefined;
  /** Granularity of statistics available for pruning. Defaults to `"page"`. */
  readonly statistics?: StatisticsLevel | undefined;
  /** Also writes statistics in page headers. Off by default. */
  readonly pageHeaderStatistics?: boolean | undefined;
  /** Enables a Bloom filter with default or custom sizing. Off by default. */
  readonly bloomFilter?: boolean | BloomFilterOptions | undefined;
}

/**
 * Controls how the writer groups rows and encodes columns. A row group closes when
 * either configured limit is reached. A stream chunk can span page boundaries and is
 * independent of those limits.
 *
 * With a typed schema, TypeScript checks top-level names and dotted struct paths in
 * `columns`.
 */
export interface WriteOptions<TCols extends string = string> extends ColumnWriteOptions {
  /** Maximum rows per group. Defaults to 1,048,576. Null removes the row limit. */
  readonly maxRowGroupRows?: number | null | undefined;
  /**
   * Estimated encoded bytes per group. Defaults to unlimited. Null removes the byte
   * limit.
   */
  readonly maxRowGroupBytes?: number | null | undefined;
  /** Writes page CRC-32 checksums for readers that verify them. Off by default. */
  readonly pageChecksums?: boolean | undefined;
  /**
   * Records page locations. Enabled by default and retained when page statistics
   * require a paired index.
   */
  readonly offsetIndex?: boolean | undefined;
  /**
   * Allows configured Bloom filters even on fully dictionary-encoded chunks.
   * Defaults to true.
   */
  readonly bloomFilterForDictionary?: boolean | undefined;
  /**
   * Byte limit for min/max values in chunk and page header statistics. Defaults to
   * 64. Null disables truncation.
   */
  readonly statisticsTruncateLength?: number | null | undefined;
  /**
   * Byte limit for min/max values in column indexes. Defaults to 64. Null disables
   * truncation.
   */
  readonly columnIndexTruncateLength?: number | null | undefined;
  /** Requests distinct counts in row group statistics. Off by default. */
  readonly rowGroupDistinctCounts?: boolean | undefined;
  /**
   * Uses Parquet type annotations intended for wider reader compatibility. Off by
   * default.
   */
  readonly coerceTypes?: boolean | undefined;
  /** Writer identification stored in the file footer. */
  readonly createdBy?: string | undefined;
  /**
   * File metadata appended after schema metadata. Null records a key without a
   * value.
   */
  readonly keyValueMetadata?: Readonly<Record<string, string | null>> | undefined;
  /**
   * Overrides by field name or dotted path. An exact top-level name wins over
   * splitting on dots. A group setting applies to its descendants. A more specific
   * path overrides matching settings on the group.
   */
  readonly columns?: Partial<Record<TCols, ColumnWriteOptions>> | undefined;
  /** Encodes leaf columns on parallel worker threads. Off by default. */
  readonly parallelColumns?: boolean | undefined;
  /**
   * Positive chunk emission threshold for streaming sinks. Defaults to 256 KiB.
   * Individual chunks may be larger or smaller.
   */
  readonly chunkBytes?: number | undefined;
  /**
   * Cancels pending asynchronous work. Cancellation cannot retract bytes already
   * sent to the destination.
   */
  readonly signal?: AbortSignal | undefined;
}

/** Options for asynchronous in-memory `writeParquetToBuffer`. */
export type BufferWriteOptions<TCols extends string = string> = Omit<
  WriteOptions<TCols>,
  "chunkBytes"
>;

/** Options for synchronous in-memory `writeParquetToBufferSync`. */
export type SyncWriteOptions<TCols extends string = string> = Omit<
  WriteOptions<TCols>,
  "signal" | "chunkBytes"
>;

/**
 * Progress of an open writer. Completed groups and the currently buffered group are
 * counted separately.
 */
export interface WriteMetrics {
  /** Parquet bytes produced so far, including bytes still buffered for output. */
  readonly bytesWritten: number;
  /** Completed row groups. */
  readonly rowGroupsWritten: number;
  /** Rows in completed groups. */
  readonly rowsWritten: number;
  /** Rows in the open group. */
  readonly bufferedRows: number;
  /** Estimated encoded size of the open group in bytes. */
  readonly estimatedRowGroupBytes: number;
  /** Estimated bytes held by the active column encoders. */
  readonly memoryBytes: number;
}

/** Final file totals after the writer has emitted the footer. */
export interface WriteResult {
  /** Total rows in the file. */
  readonly numRows: number;
  /** Total completed row groups. */
  readonly numRowGroups: number;
  /** Total encoded bytes, including the footer. */
  readonly bytesWritten: number;
}

/**
 * A local path, a `file:` URL, a custom sink or a Web writable stream. Opening a
 * local output creates the file or truncates an existing one.
 */
export type ParquetOutput = string | URL | AsyncWriteSink | WritableStream<Uint8Array>;

/**
 * Column values plus a row validity mask. This allows a typed array to represent
 * missing values without reserving a sentinel.
 */
export interface NullableColumnInput<
  TValue = unknown,
  TColArray extends NumericTypedArray = NumericTypedArray,
> {
  /**
   * One logical value per row, including storage for rows marked null. Fixed-size
   * lists can use a flat typed array.
   */
  readonly values: ([TColArray] extends [never] ? never : TColArray) | readonly TValue[];
  /**
   * True or a set bit means valid. A boolean array has one entry per row. A packed
   * bitmap starts at the least significant bit of byte zero and needs at least
   * `Math.ceil(rows / 8)` bytes.
   */
  readonly validity?: Uint8Array | readonly boolean[] | null | undefined;
}

/**
 * A single column supplied as a reader view, a compatible typed array, an array of
 * row values or values with an explicit validity mask.
 */
export type ColumnValuesInput<
  TValue = unknown,
  TColArray extends NumericTypedArray = NumericTypedArray,
> =
  | ColumnView
  | ([TColArray] extends [never] ? never : TColArray)
  | NullableColumnInput<TValue, TColArray>
  | readonly TValue[];

/**
 * A map from every top-level field name to its column. All columns must represent
 * the same number of rows.
 */
export type ColumnsInput<S extends Schema = Schema> =
  S extends TypedSchema<infer TFields>
    ? 0 extends 1 & TFields
      ? Readonly<Record<string, ColumnValuesInput>>
      : string extends keyof TFields
        ? Readonly<Record<string, ColumnValuesInput>>
        : {
            readonly [K in keyof TFields]: TFields[K] extends FieldDef<
              infer V,
              any,
              infer TColArray,
              any
            >
              ? ColumnValuesInput<V, TColArray>
              : ColumnValuesInput;
          }
    : Readonly<Record<string, ColumnValuesInput>>;

/** A synchronous or asynchronous sequence of row objects for a one-shot write. */
export type RowInput<S extends Schema = Schema> =
  | Iterable<InferWriteRow<S>>
  | AsyncIterable<InferWriteRow<S>>;

/** One reader batch or a sequence of batches, including an open scan. */
export type BatchInput =
  | ColumnBatch
  | Iterable<ColumnBatch>
  | AsyncIterable<ColumnBatch>;

/**
 * A one-shot writer accepts one column map, a reader batch, or a synchronous or
 * asynchronous iterable mixing rows and batches. Arrays from `readParquet()` and
 * scans can pass through directly.
 *
 * An iterable of plain objects represents rows. For multiple column maps, a
 * streaming writer accepts a separate `writeColumns()` call for each map.
 */
export type WriteDataInput<S extends Schema = Schema> =
  | SyncWriteDataInput<S>
  | AsyncIterable<ColumnBatch | InferWriteRow<S>>;

/**
 * A column map, reader batch or synchronous iterable of rows and batches.
 * Asynchronous producers require an async writer.
 */
export type SyncWriteDataInput<S extends Schema = Schema> =
  | ColumnBatch
  | ColumnsInput<S>
  | Iterable<ColumnBatch | InferWriteRow<S>>;

/**
 * A writer that accepts successive batches and produces one Parquet file. Writes,
 * flushes and close run in call order. Input arrays must remain unchanged until the
 * corresponding write settles.
 *
 * If input validation rejects a write before any rows from that call reach the
 * encoder, the writer remains open and accepts subsequent writes. Once a call has
 * committed rows (for example, an earlier internal chunk of a large `writeColumns()`
 * or `writeRows()` call) or hits an I/O or abort error, the writer enters the
 * failed state, aborts the sink, and rejects further writes.
 *
 * Only `close()` completes the file. Leaving an `await using` scope with the writer
 * still open aborts it. For automatic close on success and abort on failure,
 * `withParquetWriter` manages the scope.
 */
export interface ParquetWriter<S extends Schema = Schema> extends AsyncDisposable {
  /** Immutable snapshot used to interpret all writes. */
  readonly schema: S extends TypedSchema<infer TFields> ? TypedSchema<TFields> : Schema;
  /**
   * Appends columns with the same logical row count. Every top-level field must be
   * present, including nullable fields.
   *
   * Inputs larger than the internal chunk limit (131,072 rows by default, or
   * `maxRowGroupRows` rounded down to a multiple of 8 when in `[16_384, 262_144]`)
   * are split into sequential chunks. A validation failure in the first chunk keeps
   * the writer open; a failure in a later chunk fails and closes the writer because
   * earlier chunks were already committed.
   */
  writeColumns(columns: ColumnsInput<S>): Promise<void>;
  /**
   * Appends a synchronous iterable of row objects. One-shot async writers can also
   * consume asynchronous iterables.
   *
   * Rows are encoded in chunks of 65,536. A validation failure before the first
   * chunk commits keeps the writer open; a failure in a later chunk fails and
   * closes the writer.
   */
  writeRows(rows: Iterable<InferWriteRow<S>>): Promise<void>;
  /**
   * Appends a compatible batch returned by the reader, including a slice. A plain
   * object with matching properties is not a reader batch. Validation errors leave
   * the writer open.
   */
  writeBatch(batch: ColumnBatch): Promise<void>;
  /**
   * Completes the current row group and flushes its encoded bytes. Subsequent rows
   * start a new group.
   */
  flushRowGroup(): Promise<void>;
  /**
   * Forwards encoded bytes already available to the destination. Rows in the current
   * group can remain buffered, so a flush may emit no bytes.
   */
  flush(): Promise<void>;
  /** Adds a key and optional value to the footer before close. */
  appendMetadata(key: string, value: string | null): void;
  /** Returns current progress. The result of `close()` includes the final file size. */
  metrics(): WriteMetrics;
  /**
   * Finishes the last group, writes the footer and closes the sink. After success,
   * repeated calls return the same totals.
   */
  close(): Promise<WriteResult>;
  /**
   * Stops the writer and rejects pending work. Bytes already delivered to the
   * destination cannot be recalled. The sink's abort hook runs at most once.
   *
   * The promise waits for sink cleanup. On a Web stream, a pending write that
   * ignores cancellation can delay abort and keep the stream locked indefinitely.
   */
  abort(reason?: unknown): Promise<void>;
}
