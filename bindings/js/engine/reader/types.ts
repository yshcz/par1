import type {
  AsyncReadSource,
  ColumnBatch,
  IoHints,
  IoHintsOptions,
  IoHintsPreset,
  MaterializeOptions,
  ReadSourceBase,
  Schema,
  SizedReadSource,
  SuffixReadResult,
  SuffixReadSource,
  TimeUnit,
  TypedSchema,
} from "@par1/core";

export type {
  AsyncReadSource,
  IoHints,
  IoHintsOptions,
  IoHintsPreset,
  ReadSourceBase,
  SizedReadSource,
  SuffixReadResult,
  SuffixReadSource,
};

/**
 * Codec recorded in a file's footer. A file may use a codec unavailable in the
 * current build.
 */
export type WireCompressionCodec =
  | "uncompressed"
  | "snappy"
  | "gzip"
  | "lzo"
  | "brotli"
  | "lz4-hadoop"
  | "lz4-raw"
  | "zstd";

/** Whether to decode column chunk metadata at open time or when a scan needs it. */
export type FooterMode = "eager" | "lazy";

/**
 * When opening a file, `"skip"` defers index reads, `"optional"` loads usable
 * indexes, and `"required"` fails if no index is recorded or a recorded index cannot
 * be loaded.
 */
export type PageIndexPolicy = "skip" | "optional" | "required";

/**
 * `"eager"` fetches all needed columns of a row group together upfront.
 * `"filter-first"` reads filter columns ahead of the remaining data.
 * `"adaptive"` chooses per group using storage hints and the fraction of rows
 * passing the filter.
 */
export type FetchPolicy = "adaptive" | "eager" | "filter-first";

/**
 * Invalid UTF-8 raises an error in strict mode. Replacement mode substitutes U+FFFD
 * for malformed sequences.
 */
export type Utf8Mode = "strict" | "replace";

/**
 * How requested fields match the file. Matching by field ID can preserve identity
 * across renames. Position matching depends on field order.
 */
export type FieldMatching = "name" | "field-id" | "position";

/**
 * Axis-aligned spatial bounding box for a `GEOMETRY` or `GEOGRAPHY` column
 * chunk or query predicate.
 *
 * `xmin` and `xmax` bound the X axis (`xmin > xmax` represents an antimeridian
 * wraparound box matching `x >= xmin || x <= xmax`). `ymin` and `ymax` bound
 * the Y axis. Optional `zmin`/`zmax` (elevation) and `mmin`/`mmax` (measure)
 * must be supplied as pairs when present.
 */
export interface BoundingBox {
  /** Minimum X coordinate (easting or westernmost longitude). */
  readonly xmin: number;
  /** Maximum X coordinate (easting or easternmost longitude). */
  readonly xmax: number;
  /** Minimum Y coordinate (northing or southernmost latitude). */
  readonly ymin: number;
  /** Maximum Y coordinate (northing or northernmost latitude). */
  readonly ymax: number;
  /** Minimum Z coordinate (elevation), paired with `zmax`. */
  readonly zmin?: number | undefined;
  /** Maximum Z coordinate (elevation), paired with `zmin`. */
  readonly zmax?: number | undefined;
  /** Minimum M coordinate (measure), paired with `mmax`. */
  readonly mmin?: number | undefined;
  /** Maximum M coordinate (measure), paired with `mmin`. */
  readonly mmax?: number | undefined;
}

/**
 * Per-column-chunk geospatial statistics recorded in Parquet footer metadata
 * (Thrift `GeospatialStatistics`).
 */
export interface GeospatialStatistics {
  /** Spatial bounding box of the chunk's geometries, or `null` when omitted. */
  readonly bbox: BoundingBox | null;
  /**
   * Distinct ISO WKB geometry type codes observed in the chunk (for example
   * `1` for 2D Point, `2` for 2D LineString, `1001` for 3D PointZ), or `null`
   * when omitted or unknown.
   */
  readonly geospatialTypes: readonly number[] | null;
}

/** Storage details for one physical leaf in one row group. */
export interface ColumnChunkInfo {
  /** Physical Parquet path, one name per level. */
  readonly path: readonly string[];
  /** Bytes occupied by the compressed chunk. */
  readonly compressedSize: number;
  /** Chunk size in bytes before compression. */
  readonly uncompressedSize: number;
  /**
   * Value count recorded for this leaf. A repeated field can contribute several
   * values per row.
   */
  readonly numValues: number;
  /** Codec recorded for this chunk. */
  readonly compression: WireCompressionCodec;
  /** Whether the footer records a Bloom filter offset for this chunk. */
  readonly hasBloomFilter: boolean;
  /** Whether the footer records an offset index location for this chunk. */
  readonly hasOffsetIndex: boolean;
  /** Whether the footer records a column index location for this chunk. */
  readonly hasColumnIndex: boolean;
  /**
   * Geospatial statistics recorded for this column chunk, when present in the
   * Parquet footer. Omitted for non-geospatial chunks or when statistics were
   * not written.
   */
  readonly geospatialStatistics?: GeospatialStatistics | undefined;
}

/** Summary metadata for one Parquet row group. */
export interface RowGroupInfo {
  /** Zero-based position of the group in this file. */
  readonly index: number;
  /** Number of logical rows before selection or filtering. */
  readonly numRows: number;
  /** Total uncompressed size of the column chunks in bytes. */
  readonly totalByteSize: number;
  /** Total compressed bytes when recorded in the footer (or `null` if omitted). */
  readonly compressedSize: number | null;
  /** Recorded byte offset of the group, or null if absent. */
  readonly fileOffset: number | null;
  /** Ordinal stored in the footer, or null if omitted. */
  readonly ordinal: number | null;
  /** Per-chunk details when available (may be omitted under lazy footer mode). */
  readonly columns?: readonly ColumnChunkInfo[] | undefined;
}

/**
 * File-wide counts and row group metadata. A scan's projection, filters and limit
 * leave these counts unchanged.
 */
export interface FileMetadata {
  /** Parquet format version recorded in the footer. */
  readonly version: number;
  /** Total rows across all row groups. */
  readonly numRows: number;
  /** Physical leaf count. A nested top-level field can contribute several leaves. */
  readonly numColumns: number;
  /** Number of row groups in the file. */
  readonly numRowGroups: number;
  /** File size in bytes. */
  readonly fileSize: number;
  /** Writer identification string, or null if omitted. */
  readonly createdBy: string | null;
  /** Logical schema after applying the open options. */
  readonly schema: Schema;
  /** Groups in file order. */
  readonly rowGroups: readonly RowGroupInfo[];
  /**
   * File key-value metadata collapsed by key (when duplicate keys appear in a
   * Parquet footer, the last entry wins).
   */
  readonly keyValueMetadata: Readonly<Record<string, string | null>>;
}

/**
 * Cumulative work performed by one scan. A count-only scan can emit rows from
 * metadata without decoding their values.
 */
export interface ScanMetrics {
  /** Row groups decoded. */
  readonly rowGroupsRead: number;
  /** Groups skipped before decoding any page. */
  readonly rowGroupsPruned: number;
  /** Pages decompressed during this scan. */
  readonly pagesDecompressed: number;
  /** Pages skipped without decompression. */
  readonly pagesSkipped: number;
  /** Rows decoded before filtering. */
  readonly rowsDecoded: number;
  /** Rows in batches returned so far. */
  readonly rowsEmitted: number;
  /**
   * Compressed bytes consumed by the reader. Storage requests may fetch additional
   * bytes.
   */
  readonly compressedBytesConsumed: number;
}

/** A buffer with a known byte length and synchronous or asynchronous byte slicing. */
export interface AsyncBufferLike {
  readonly byteLength: number;
  /** Returns bytes in the half-open range `[start, end)`. */
  slice(
    start: number,
    end?: number,
  ): ArrayBuffer | Uint8Array | Promise<ArrayBuffer | Uint8Array>;
}

/**
 * The subset of the Blob API needed for range reads, including compatible file
 * objects.
 */
export interface BlobLike {
  readonly size: number;
  slice(start?: number, end?: number): BlobLike;
  arrayBuffer(): Promise<ArrayBuffer>;
}

/** Input accepted by `createAsyncBufferSource`. */
export type AsyncBufferInput = AsyncBufferLike | BlobLike;

/**
 * Strings are local paths. URL objects support `file:`, `http:` and `https:`. A byte
 * array supplies a complete file. A `Blob` or `File` is adapted to slice reads. An
 * {@link AsyncReadSource} supplies ranges on demand.
 */
export type ParquetInput = string | URL | Uint8Array | BlobLike | AsyncReadSource;

/** Options for `createHttpSource`. */
export interface HttpSourceOptions {
  /**
   * Headers included in range and size requests. The source supplies the Range
   * header.
   */
  readonly headers?: Readonly<Record<string, string>> | undefined;
  /** Custom `fetch` implementation (defaults to global `fetch`). */
  readonly fetch?: typeof globalThis.fetch | undefined;
  /** Scheduling hints for scans of this source. Defaults to `"remote"`. */
  readonly hints?: IoHints | undefined;
  /** Known file size in bytes (skips suffix discovery and `HEAD` when provided). */
  readonly byteLength?: number | undefined;
  /**
   * Sends this `If-Match` precondition on every request (for example a strong
   * ETag, `*`, or an ETag list). Cannot be combined with an `If-Match` entry in
   * `headers`. Disables automatic ETag pinning unless `pinETag: true` is also
   * passed.
   */
  readonly ifMatch?: string | undefined;
  /**
   * Captures the `ETag` returned by the first HTTP response, verifies it on
   * subsequent responses, and sends strong ETags as `If-Match` (when no caller
   * `If-Match` precondition is set) to prevent torn reads if the remote file is
   * overwritten mid-scan. Defaults to `true` when neither `ifMatch` nor a
   * caller-supplied `If-Match` header is set; pass `false` to opt out.
   */
  readonly pinETag?: boolean | undefined;
}

/** HTTP range source returned by `createHttpSource`. Always supports `readSuffix()`. */
export interface HttpSource extends SuffixReadSource {}

/**
 * Sliceable buffer source returned by `createAsyncBufferSource`. Always provides
 * both a known `byteLength` and `readSuffix()`.
 */
export interface AsyncBufferSource extends SizedReadSource, SuffixReadSource {
  readonly byteLength: number;
  readSuffix(length: number, signal?: AbortSignal): Promise<SuffixReadResult>;
}

/** Options for `createAsyncBufferSource`. */
export interface AsyncBufferSourceOptions {
  /** Scheduling hints for the adapted source. */
  readonly hints?: IoHints | undefined;
}

/**
 * Settings for opening a file and interpreting its schema. Individual scans choose
 * the rows and columns to return.
 */
interface OpenOptionsBase {
  /**
   * Defaults to `"eager"`. Lazy decoding can reduce opening work for wide files and
   * omit per-column details from row group summaries.
   */
  readonly footerMode?: FooterMode | undefined;
  /**
   * Initial tail read in bytes. It overrides the footer prefetch hint. A larger
   * footer can require another read.
   */
  readonly footerSizeHint?: number | undefined;
  /**
   * Index loading at open time. The default `"skip"` still allows scans to load
   * indexes on demand.
   */
  readonly pageIndex?: PageIndexPolicy | undefined;
  /** How to handle invalid UTF-8 in text columns. Defaults to `"strict"`. */
  readonly utf8Mode?: Utf8Mode | undefined;
  /**
   * Interprets unannotated byte arrays as UTF-8 text, including dictionary values.
   * Off by default.
   */
  readonly binaryAsString?: boolean | undefined;
  /**
   * Requests view storage for string and binary values after schema hints.
   * Dictionary types are unchanged.
   */
  readonly forceViewTypes?: boolean | undefined;
  /**
   * Unit for legacy INT96 timestamps. Without a compatible hint the default is
   * nanoseconds. Setting either INT96 option overrides both parts of the hint.
   */
  readonly int96TimeUnit?: TimeUnit | undefined;
  /**
   * Time zone label for INT96 timestamps. The default has no zone. Setting a zone
   * leaves the numeric values unchanged.
   */
  readonly int96Timezone?: string | undefined;
  /**
   * Matches requested fields by name by default. Field ID and position also support
   * renamed fields.
   */
  readonly fieldMatching?: FieldMatching | undefined;
  /**
   * Storage scheduling settings. Explicit options take precedence over hints
   * supplied by the source.
   */
  readonly ioHints?: IoHints | undefined;
  /** Cancels the open or metadata request. Each later scan takes its own signal. */
  readonly signal?: AbortSignal | undefined;
}

/**
 * A schema hint refines ambiguous storage types, such as a list with a known length.
 * A requested schema selects fields and validates their types using `fieldMatching`.
 * Only one override can be supplied.
 */
type OpenSchemaOverride =
  | {
      readonly schemaHint?: Schema | undefined;
      readonly requestedSchema?: undefined;
    }
  | {
      readonly schemaHint?: undefined;
      readonly requestedSchema?: Schema | undefined;
    };

/**
 * Options for reading the footer and mapping file columns to a logical schema. The
 * two schema overrides are mutually exclusive.
 */
export type OpenOptions = OpenOptionsBase & OpenSchemaOverride;

/**
 * Options for synchronous in-memory reads. Cancellation signals apply only to
 * asynchronous operations.
 */
export type SyncOpenOptions = Omit<OpenOptionsBase, "signal"> & OpenSchemaOverride;

/**
 * Selects output columns. A string matches an exact top-level name first, then a
 * dotted path. Explicit paths and field IDs refer to the original Parquet schema.
 * Leaf indices start at zero.
 */
export type ColumnSelectorInput =
  | string
  | { readonly kind: "name"; readonly name: string }
  | { readonly kind: "path"; readonly path: readonly string[] }
  | { readonly kind: "fieldId"; readonly fieldId: number }
  | { readonly kind: "leaf"; readonly leaf: number };

/**
 * An int64 value computed from the original row position or row group index. Both
 * start at zero. A named row number may add an offset.
 */
export type VirtualColumnSpec =
  | "rowNumber"
  | "rowGroupIndex"
  | { readonly kind: "rowNumber"; readonly offset?: number | undefined }
  | { readonly kind: "rowGroupIndex" };

/**
 * Selects positions in the original file before filtering. All positions are
 * zero-based and remain file-relative even when `rowGroups` is set.
 *
 * At most one of `indices`, `excludeIndices`, `ranges` and `excludeRanges` can
 * accompany `rowGroups`.
 */
export interface RowsOptions {
  /** Row group indices to visit in the specified order. */
  readonly rowGroups?: readonly number[] | undefined;
  /**
   * File row numbers to keep. Bigints preserve positions beyond the safe integer
   * range.
   */
  readonly indices?: readonly (number | bigint)[] | BigUint64Array | undefined;
  /** File row numbers to omit, for example positions from a deletion vector. */
  readonly excludeIndices?: readonly (number | bigint)[] | BigUint64Array | undefined;
  /** Half-open row ranges to keep. `[[5, 8]]` selects rows 5, 6 and 7. */
  readonly ranges?: readonly (readonly [number, number])[] | undefined;
  /** Half-open row ranges to omit. The end position remains eligible. */
  readonly excludeRanges?: readonly (readonly [number, number])[] | undefined;
}

/**
 * Controls which metadata the reader can use to rule out matches. Omitted checks
 * remain enabled.
 */
export interface PruningOptions {
  /** Uses row group statistics to skip groups. */
  readonly rowGroupStats?: boolean | undefined;
  /** Uses page statistics and offsets to skip pages during a scan. */
  readonly pageIndex?: boolean | undefined;
  /** Tests candidate values against available Bloom filters. */
  readonly bloomFilters?: boolean | undefined;
  /** Checks dictionary entries when they can rule out a match. */
  readonly dictionaryPages?: boolean | undefined;
}

/**
 * A filter literal interpreted using the target column's type.
 *
 * - `timestamp`: `number` is Unix milliseconds (matching `timestamps: "number"`),
 *   `bigint` is a raw count in the column's declared unit, and `Date` is an instant.
 * - `date32`: `number` and `bigint` are days since `1970-01-01`; `Date` is an
 *   instant in milliseconds (for equality, only midnight UTC matches a day).
 * - `date64`: `number`, `bigint`, and `Date` represent Unix milliseconds.
 * - `decimal32` / `decimal64` / `decimal128` / `decimal256`: `string` and `number`
 *   are scaled decimal values, `bigint` is the unscaled integer at the column's
 *   scale, and `Uint8Array` is the raw little-endian two's-complement integer.
 * - `uuid`: hyphenated or 32-hex string, or a 16-byte `Uint8Array`.
 */
export type ScalarInput =
  | boolean
  | number
  | bigint
  | string
  | Uint8Array
  | Date;

declare abstract class FilterExprBrand {
  // Prototype method with `this: never` keeps filter expressions opaque so plain
  // object literals cannot forge an AST while remaining compatible across patch
  // versions of the package.
  "~par1Filter"(this: never): "FilterExpr";
}

/**
 * An opaque filter expression built from column tests and boolean operators. A row
 * passes only when the whole expression is true. A null comparison can remain
 * unknown even after negation.
 */
export interface FilterExpr extends FilterExprBrand {}

/** A test on one column, with optional handling for missing values. */
export interface ConditionExpr extends FilterExpr {
  /**
   * Returns a new condition that accepts nulls before any enclosing negation. For a
   * null score, `not(col("score").gt(0).orNull())` is false.
   */
  orNull(): ConditionExpr;
}

/**
 * A column to test in a scan. Most comparisons with null yield an unknown result.
 * `isNull()` tests for missing values and `orNull()` also admits them to an ordinary
 * comparison.
 */
export interface ColumnRef {
  /** Matches values equal to the literal. */
  eq(value: ScalarInput): ConditionExpr;
  /** Matches non-null values different from the literal. */
  ne(value: ScalarInput): ConditionExpr;
  /** Matches values strictly below the bound. */
  lt(value: ScalarInput): ConditionExpr;
  /** Matches values at or below the bound. */
  le(value: ScalarInput): ConditionExpr;
  /** Matches values strictly above the bound. */
  gt(value: ScalarInput): ConditionExpr;
  /** Matches values at or above the bound. */
  ge(value: ScalarInput): ConditionExpr;
  /** Matches the closed interval from `low` through `high`, including both endpoints. */
  between(low: ScalarInput, high: ScalarInput): ConditionExpr;
  /** Matches any member of the supplied set. */
  isIn(values: readonly ScalarInput[]): ConditionExpr;
  /** Matches non-null values outside the supplied set. */
  notIn(values: readonly ScalarInput[]): ConditionExpr;
  /**
   * Tests whether the value is missing. A null parent struct also makes a nested
   * field null.
   */
  isNull(): ConditionExpr;
  /** Tests whether the value is present. An empty list counts as present. */
  isNotNull(): ConditionExpr;
  /** Matches a literal string or byte prefix. */
  startsWith(prefix: string | Uint8Array): ConditionExpr;
  /** Matches a literal string or byte suffix. */
  endsWith(suffix: string | Uint8Array): ConditionExpr;
  /** Matches a contiguous string or byte sequence. */
  contains(needle: string | Uint8Array): ConditionExpr;
  /** Matches non-null values that lack the sequence. */
  notContains(needle: string | Uint8Array): ConditionExpr;
  /**
   * Matches a SQL LIKE pattern. `%` matches any sequence. `_` matches one Unicode
   * scalar in text or one byte in binary data. An explicit escape must occupy one
   * UTF-8 byte.
   */
  like(pattern: string | Uint8Array, escape?: string): ConditionExpr;
  /** Matches non-null values that fail the same pattern test as `like()`. */
  notLike(pattern: string | Uint8Array, escape?: string): ConditionExpr;
  /**
   * Matches rows whose geospatial ISO WKB bounding box may intersect `bbox`
   * (candidate bounding-box filter, not exact geometry intersection).
   *
   * Requires a `geometry` or `geography` column. `geometry` columns evaluate
   * component-wise planar bounding boxes and prune row groups using footer
   * `geospatialStatistics`. `geography` columns evaluate points accurately and
   * fail closed on lines, polygons, and malformed WKB so geodesic edges are
   * never falsely dropped.
   */
  bboxIntersects(bbox: BoundingBox): ConditionExpr;
}

/**
 * Tests on a single column in object notation. All tests must pass.
 * For example, `{ $gte: 10, $lt: 20 }` includes 10 and excludes 20.
 * Explicit `undefined` operator values are rejected at runtime.
 */
export interface FilterOperatorObject {
  /** Equality with null means `isNull()`. */
  readonly $eq?: ScalarInput | null;
  /** Inequality with null means `isNotNull()`. */
  readonly $ne?: ScalarInput | null;
  /** Exclusive upper bound. */
  readonly $lt?: ScalarInput;
  /** Inclusive upper bound. */
  readonly $lte?: ScalarInput;
  /** Exclusive lower bound. */
  readonly $gt?: ScalarInput;
  /** Inclusive lower bound. */
  readonly $gte?: ScalarInput;
  /** Matches any listed value. */
  readonly $in?: readonly ScalarInput[];
  /** Excludes the listed values. */
  readonly $nin?: readonly ScalarInput[];
  /** Literal prefix. */
  readonly $startsWith?: string | Uint8Array;
  /** Literal suffix. */
  readonly $endsWith?: string | Uint8Array;
  /** Required literal substring or byte sequence. */
  readonly $contains?: string | Uint8Array;
  /** Excluded literal substring or byte sequence. */
  readonly $notContains?: string | Uint8Array;
  /** SQL LIKE pattern with `%` and `_` wildcards. */
  readonly $like?: string | Uint8Array;
  /** Negated SQL LIKE pattern. */
  readonly $notLike?: string | Uint8Array;
  /** Candidate geospatial bounding-box intersection on a `geometry` or `geography` column. */
  readonly $bboxIntersects?: BoundingBox;
  /** True matches missing values. False matches present values. */
  readonly $isNull?: boolean;
  /**
   * Also admits nulls for value comparisons on this column. Requires another
   * operator.
   */
  readonly $orNull?: boolean;
}

/** Valid predicate value for a single column inside a {@link FilterObject}. */
export type FilterColumnCondition = ScalarInput | null | FilterOperatorObject;

/**
 * Object shorthand for a filter. Sibling entries are combined with AND. A scalar
 * tests equality and `null` tests for a missing value. `$or`, `$and` and `$not`
 * group nested filters. Explicit `undefined` condition values are rejected at
 * runtime.
 */
export type FilterObject = {
  readonly $and?: readonly FilterInput[];
  readonly $or?: readonly FilterInput[];
  readonly $not?: FilterInput;
} & (
  | { readonly $and: readonly FilterInput[] }
  | { readonly $or: readonly FilterInput[] }
  | { readonly $not: FilterInput }
  | { readonly [column: string]: FilterColumnCondition }
);

/**
 * Either a builder expression or an object filter. Both forms can appear in the same
 * boolean expression.
 */
export type FilterInput = FilterExpr | FilterObject;

/**
 * Controls one pass over an open file. The reader selects file positions with
 * `rows`, applies `filter`, skips `offset` matches and returns at most `limit` rows.
 *
 * A filter can refer to a column omitted from the result. Specifying `columns` or
 * `virtualColumns` makes the output schema dynamic.
 */
export interface ScanOptions {
  /**
   * File columns to return, once each in schema order. Omission selects all. An
   * empty array selects no file columns and still permits filters and virtual
   * columns.
   */
  readonly columns?: readonly ColumnSelectorInput[] | undefined;
  /**
   * Named position columns appended after the selected file columns. Their values
   * retain the original file positions after filtering.
   */
  readonly virtualColumns?: Readonly<Record<string, VirtualColumnSpec>> | undefined;
  /**
   * Keeps rows where this expression is true. For example, `{ score: { $gte: 90 } }`
   * keeps scores of at least 90.
   */
  readonly filter?: FilterInput | undefined;
  /** Selects original file positions or row groups before the filter runs. */
  readonly rows?: RowsOptions | undefined;
  /** Maximum matches to return after the offset. Omission has no limit. */
  readonly limit?: number | undefined;
  /** Number of matching rows to skip. Defaults to zero. */
  readonly offset?: number | undefined;
  /**
   * Maximum rows per batch, normally 8192. Must be positive. A scan with no output
   * columns yields one batch per surviving group.
   */
  readonly batchSize?: number | undefined;
  /**
   * Soft target for decoded batch size in bytes. Defaults to 16 MiB. A single wide
   * row can exceed it.
   */
  readonly batchBytes?: number | undefined;
  /** Byte budget for each window of rows tested by a filter. Defaults to 16 MiB. */
  readonly windowBytes?: number | undefined;
  /**
   * When to fetch output columns relative to filter columns. Defaults to
   * `"adaptive"`.
   */
  readonly fetchPolicy?: FetchPolicy | undefined;
  /**
   * Budget for compressed bytes buffered or in flight ahead of decoding. Defaults to
   * 192 MiB.
   */
  readonly prefetchBytes?: number | undefined;
  /** Scheduling settings for this scan. These override hints on a custom source. */
  readonly ioHints?: IoHints | undefined;
  /** Verifies CRC-32 when a page carries a checksum. Off by default. */
  readonly verifyChecksums?: boolean | undefined;
  /** Controls which checks can skip groups or pages without decoding their values. */
  readonly pruning?: PruningOptions | undefined;
  /**
   * Cancels further reading with an `aborted` error. Batches already returned remain
   * usable.
   */
  readonly signal?: AbortSignal | undefined;
}

/** Options for creating a synchronous scan via {@link SyncParquetFile.scan}. */
export type SyncScanOptions = Omit<ScanOptions, "signal">;

/** Opening and scan options for collecting all matching batches. */
export type ReadParquetOptions = OpenOptions & ScanOptions;

/** Opening, scan and conversion options for collecting all matching rows as objects. */
export type ReadParquetRowsOptions = OpenOptions & ScanOptions & MaterializeOptions;

/**
 * An asynchronous sequence of batches with one shared cursor. Iteration,
 * `nextBatch()` and the readable stream all consume that cursor.
 *
 * The scan can outlive the file that created it. Leaving a `for await` loop closes
 * the scan. Explicit `close()` and `await using` also release its resources.
 */
export interface ParquetScan<S extends Schema = Schema>
  extends AsyncIterable<ColumnBatch<S>>, AsyncDisposable {
  /**
   * Reads the next batch or returns null after exhaustion or close. Overlapping
   * calls run in order.
   */
  nextBatch(): Promise<ColumnBatch<S> | null>;
  /** Exposes the remaining batches as a Web stream. Cancellation closes the scan. */
  toReadableStream(): ReadableStream<ColumnBatch<S>>;
  /** Returns a snapshot of this scan's work so far. */
  metrics(): ScanMetrics;
  /**
   * Ends the scan. Repeated calls are safe, and batches already returned remain
   * valid.
   */
  close(): Promise<void>;
}

/**
 * A synchronous cursor over an in-memory file. The scan retains the input
 * independently of the file handle. Leaving a `for...of` loop or a `using` scope
 * closes the scan.
 */
export interface SyncParquetScan<S extends Schema = Schema>
  extends Iterable<ColumnBatch<S>>, Disposable {
  /** Reads the next batch or returns null after exhaustion or close. */
  nextBatch(): ColumnBatch<S> | null;
  /** Returns a snapshot of this scan's work so far. */
  metrics(): ScanMetrics;
  /**
   * Ends the scan. Repeated calls are safe, and batches already returned remain
   * valid.
   */
  close(): void;
}

/**
 * An open file with a parsed footer shared by independent scans. Each scan can
 * choose its own projection and filter.
 *
 * After `close()` or `await using` disposal, new scans and byte range queries fail
 * with `invalid-input`. Existing scans keep their own source handles.
 */
export interface ParquetFile<S extends Schema = Schema> extends FileMetadata, AsyncDisposable {
  /** Logical schema used for scans before column selection. */
  readonly schema: S extends TypedSchema<infer TFields> ? TypedSchema<TFields> : Schema;
  /** Returns the cached file metadata without reopening the source. */
  metadata(): FileMetadata;
  /**
   * Returns groups whose compressed byte midpoint falls in `[start, end)`. Adjacent
   * ranges assign each group to just one worker.
   */
  rowGroupsInByteRange(start: number, end: number): readonly number[];
  /**
   * Starts an independent scan. With no column or virtual column overrides, the
   * batch keeps the file's schema type.
   */
  scan(
    options?: Omit<ScanOptions, "columns" | "virtualColumns"> & {
      readonly columns?: undefined;
      readonly virtualColumns?: undefined;
    },
  ): ParquetScan<S>;
  /**
   * Starts an independent scan with a runtime output schema. Column selection or
   * virtual columns can change the row shape.
   */
  scan(options?: ScanOptions): ParquetScan;
  /**
   * Closes this file for new scans and byte range queries. Existing scans and
   * decoded batches remain usable. Repeated calls are safe.
   */
  close(): Promise<void>;
}

/**
 * An in-memory file with a parsed footer shared by synchronous scans. After
 * `close()` or `using` disposal, new scans and byte range queries fail with
 * `invalid-input`.
 */
export interface SyncParquetFile<S extends Schema = Schema> extends FileMetadata, Disposable {
  /** Logical schema used for scans before column selection. */
  readonly schema: S extends TypedSchema<infer TFields> ? TypedSchema<TFields> : Schema;
  /** Returns the cached file metadata without reopening the source. */
  metadata(): FileMetadata;
  /**
   * Returns groups whose compressed byte midpoint falls in `[start, end)`. Adjacent
   * ranges assign each group to just one worker.
   */
  rowGroupsInByteRange(start: number, end: number): readonly number[];
  /**
   * Starts an independent scan. With no column or virtual column overrides, the
   * batch keeps the file's schema type.
   */
  scan(
    options?: Omit<SyncScanOptions, "columns" | "virtualColumns"> & {
      readonly columns?: undefined;
      readonly virtualColumns?: undefined;
    },
  ): SyncParquetScan<S>;
  /**
   * Starts an independent scan with a runtime output schema. Column selection or
   * virtual columns can change the row shape.
   */
  scan(options?: SyncScanOptions): SyncParquetScan;
  /**
   * Closes this file for new scans and byte range queries. Existing scans and
   * decoded batches remain usable. Repeated calls are safe.
   */
  close(): void;
}
