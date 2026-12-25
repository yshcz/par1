import { ParquetError, isParquetError, toParquetError } from "./errors.js";

/**
 * Converts an aborted `AbortSignal`'s reason into a `ParquetError("aborted")`,
 * preserving custom reasons (`Error`, strings, arbitrary values) in `cause`.
 */
export function abortError(signal: AbortSignal): ParquetError {
  const reason: unknown = signal.reason;
  if (isParquetError(reason) && reason.code === "aborted") {
    return toParquetError(reason);
  }

  const message =
    reason instanceof Error || (typeof DOMException !== "undefined" && reason instanceof DOMException)
      ? reason.message || "Operation aborted"
      : typeof reason === "string" && reason.length > 0
        ? reason
        : "Operation aborted";

  return new ParquetError("aborted", message, {
    cause: reason !== undefined ? reason : new DOMException("Operation aborted", "AbortError"),
  });
}

/** Synchronously throws `ParquetError("aborted")` if `signal` is already aborted. */
export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw abortError(signal);
  }
}

/**
 * Aborting ends the wait. The underlying operation can still finish, so callers
 * that open a resource must also dispose of a handle that arrives after abort.
 * The rejection handler stays attached even for an already aborted signal.
 */
export async function raceWithAbort<T>(
  promise: PromiseLike<T> | T,
  signal?: AbortSignal,
): Promise<T> {
  const settled = Promise.resolve(promise);
  if (signal?.aborted) {
    void settled.catch(() => {});
    throw abortError(signal);
  }
  if (signal === undefined) {
    return settled;
  }

  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      reject(abortError(signal));
    };

    signal.addEventListener("abort", onAbort, { once: true });
    settled.then(
      (val) => {
        signal.removeEventListener("abort", onAbort);
        if (signal.aborted) {
          onAbort();
        } else {
          resolve(val);
        }
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        if (signal.aborted) {
          onAbort();
        } else {
          reject(err);
        }
      },
    );
  });
}
