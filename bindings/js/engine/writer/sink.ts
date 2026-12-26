import { ParquetError, isParquetError } from "@par1/core";
import { toParquetError } from "@par1/core/internal";
import type { AsyncWriteSink } from "./types.js";

function wrapSinkError(err: unknown): ParquetError {
  const mapped = toParquetError(err);
  if (mapped.code === "general" && !isParquetError(err)) {
    return new ParquetError("io", mapped.message, { cause: err });
  }
  return mapped;
}

/**
 * Locks a Web writable stream and adapts it to an {@link AsyncWriteSink}. Each write
 * waits for the stream to be ready and for the chunk to be accepted.
 *
 * Closing or aborting releases the lock after the operation settles. A write that
 * ignores cancellation and never settles can keep abort pending and the stream
 * locked indefinitely.
 */
export function createStreamSink(stream: WritableStream<Uint8Array>): AsyncWriteSink {
  if (typeof stream !== "object" || stream === null || typeof stream.getWriter !== "function") {
    throw new ParquetError("invalid-input", "createStreamSink requires a WritableStream<Uint8Array>");
  }

  const writer = stream.getWriter();
  let released = false;

  const release = (): void => {
    if (!released) {
      released = true;
      try {
        writer.releaseLock();
      } catch {
        // Already released.
      }
    }
  };

  return {
    async write(chunk: Uint8Array): Promise<void> {
      try {
        await writer.ready;
        await writer.write(chunk);
      } catch (err) {
        // Keep the writer attached until abort() runs so the caller can abort
        // the underlying stream without hitting a detached-writer TypeError.
        throw wrapSinkError(err);
      }
    },

    async close(): Promise<void> {
      if (released) {
        return;
      }

      try {
        await writer.close();
      } catch (err) {
        throw wrapSinkError(err);
      } finally {
        release();
      }
    },

    async abort(reason?: unknown): Promise<void> {
      if (released) {
        return;
      }

      try {
        await writer.abort(reason);
      } finally {
        release();
      }
    },
  };
}
