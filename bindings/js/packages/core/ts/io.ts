/** Scheduling defaults for local storage, remote requests or memory buffers. */
export type IoHintsPreset = "local" | "remote" | "in-memory";

/**
 * Controls the trade-off between extra bytes read and the number of storage
 * requests. Explicit fields override the selected preset.
 */
export interface IoHintsOptions {
  /** Base settings for the source. Omission keeps the source's defaults. */
  readonly preset?: IoHintsPreset | undefined;
  /**
   * Largest gap in bytes eligible for merging. Zero still permits adjacent or
   * overlapping ranges.
   */
  readonly coalesceGap?: number | undefined;
  /**
   * Maximum extra gap bytes as an integer percentage of requested bytes, from 0 to
   * 255. A value of 25 allows one extra byte per four requested. Null removes this
   * percentage limit.
   */
  readonly maxCoalesceOverreadPercent?: number | null | undefined;
  /**
   * Reads larger than this byte count can split into several requests. Zero removes
   * the limit.
   */
  readonly maxFetchBytes?: number | undefined;
  /** Target number of simultaneous reads per file. Zero counts as one. */
  readonly concurrency?: number | undefined;
  /** Initial number of bytes to read from the end of the file. */
  readonly footerPrefetchBytes?: number | undefined;
  /**
   * Marks data as immediately available in memory, bypassing coalescing and the byte
   * budget.
   */
  readonly inMemory?: boolean | undefined;
}

/** A storage preset or a preset with individual scheduling overrides. */
export type IoHints = IoHintsPreset | IoHintsOptions;

/** Result returned by {@link AsyncReadSource.readSuffix}. */
export interface SuffixReadResult {
  /** Total size of the source in bytes. */
  readonly fileSize: number;
  /** Final bytes of the file, up to the requested length. */
  readonly data: Uint8Array;
}

/** Shared read contract implemented by all random-access read sources. */
export interface ReadSourceBase {
  /**
   * Reads exactly `length` bytes at the absolute byte offset. A short result is an
   * unexpected end of file.
   */
  readAt(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
  /** Optional I/O hints guiding coalescing, splitting, and concurrency. */
  readonly hints?: IoHints | undefined;
}

/**
 * Random-access source with a known byte length. Implement this interface when the
 * object size is known upfront (with optional {@link readSuffix} acceleration).
 */
export interface SizedReadSource extends ReadSourceBase {
  /** Total file length in bytes. */
  readonly byteLength: number;
  /**
   * Returns up to the last `length` bytes and the full file size together. This can
   * save a separate size request.
   */
  readSuffix?(length: number, signal?: AbortSignal): Promise<SuffixReadResult>;
}

/**
 * Random-access source that discovers file size and tail bytes via {@link readSuffix}.
 * Implement this interface when the object size is unknown before opening.
 */
export interface SuffixReadSource extends ReadSourceBase {
  /** Total file length in bytes when known upfront. */
  readonly byteLength?: number | undefined;
  /**
   * Returns up to the last `length` bytes and the full file size together. This can
   * save a separate size request.
   */
  readSuffix(length: number, signal?: AbortSignal): Promise<SuffixReadResult>;
}

/**
 * Random access to a file stored outside the local filesystem. The reader requires
 * `readAt` together with at least one of `byteLength` ({@link SizedReadSource}) or
 * `readSuffix` ({@link SuffixReadSource}). When both are present it uses
 * `readSuffix` to open the file.
 *
 * The reader can issue several calls concurrently. All calls must refer to the same
 * version of the file.
 */
export type AsyncReadSource = SizedReadSource | SuffixReadSource;

/**
 * A destination for an ordered sequence of Parquet byte chunks. The writer waits for
 * each write before delivering the next chunk. An asynchronous sink can delay
 * completion to apply backpressure.
 */
export interface AsyncWriteSink {
  /** Accepts the next chunk. A rejected promise fails the write. */
  write(chunk: Uint8Array): Promise<void> | void;
  /** Runs after the last chunk, including the footer, has been accepted. */
  close?(): Promise<void> | void;
  /**
   * Runs at most once during abort or failure cleanup. The writer waits for cleanup
   * when explicitly aborted.
   */
  abort?(reason?: unknown): Promise<void> | void;
}
