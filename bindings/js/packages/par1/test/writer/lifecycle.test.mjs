import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import {
  ParquetError,
  createParquetWriter,
  openParquetSync,
  p,
  readMetadataSync,
  readParquet,
  readParquetRows,
  schema,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "@par1/par1";
import { concatChunks } from "../fixtures/paths.mjs";

describe("@par1/par1 writer lifecycle, cancellation & concurrency", () => {
  it("handles sink write errors without writing corrupt footers or masking primary errors", async () => {
    const s = schema({ id: p.int32(), text: p.utf8() });

    let writeCalls = 0;
    let closeCalled = false;
    let abortCalled = false;
    const failingSink = {
      write() {
        writeCalls += 1;
        if (writeCalls === 1) {
          throw new Error("disk full");
        }
      },
      close() {
        closeCalled = true;
      },
      abort() {
        abortCalled = true;
        throw new Error("secondary abort failure");
      },
    };

    await assert.rejects(
      () =>
        writeParquet(
          failingSink,
          s,
          { id: new Int32Array(2000), text: new Array(2000).fill("payload-data") },
          { chunkBytes: 256, maxRowGroupRows: 500 },
        ),
      (err) => err instanceof ParquetError && /disk full/.test(err.message),
    );
    assert.equal(abortCalled, true);
    assert.equal(closeCalled, false);

    // WritableStream sink releases lock cleanly after write error and rejects subsequent close.
    let streamWriteFailCount = 0;
    const errStream = new WritableStream({
      write() {
        streamWriteFailCount += 1;
        throw new Error("stream broken");
      },
    });

    const w = await createParquetWriter(errStream, s, {
      compression: "uncompressed",
      chunkBytes: 128,
      maxRowGroupRows: 100,
    });
    await assert.rejects(
      () =>
        w.writeColumns({
          id: new Int32Array(200),
          text: Array.from({ length: 200 }, (_, i) => `row-${i}-payload-bytes`),
        }),
      (err) => err instanceof ParquetError && err.code === "io" && /stream broken/.test(err.message),
    );
    assert.equal(streamWriteFailCount, 1);
    assert.equal(errStream.locked, false);

    await w[Symbol.asyncDispose]();
    await assert.rejects(
      () => w.close(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("propagates abort() and AbortSignal, releases stream locks, and avoids hung-sink deadlocks", async () => {
    const s = schema({ id: p.int32(), text: p.utf8() });

    // Explicit abort() on healthy WritableStream invokes underlyingSink.abort() and releases lock.
    let streamAbortReason = null;
    const okStream = new WritableStream({
      write() {},
      abort(reason) {
        streamAbortReason = reason;
      },
    });
    const w2 = await createParquetWriter(okStream, s);
    await w2.abort("user-cancel");
    assert.equal(streamAbortReason, "user-cancel");
    assert.equal(okStream.locked, false);
    await assert.rejects(
      () => w2.writeColumns({ id: [1], text: ["a"] }),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    // Pre-aborted AbortSignal rejects writer creation.
    const preCtrl = new AbortController();
    preCtrl.abort();
    await assert.rejects(
      () => createParquetWriter({ write() {} }, s, { signal: preCtrl.signal }),
      (err) => err instanceof ParquetError && err.code === "aborted",
    );

    // Aborted AbortSignal with custom Error preserves cause and releases stream lock.
    const ctrl = new AbortController();
    const customAbortErr = new Error("timed out");
    const sigStream = new WritableStream({ write() {} });
    const w3 = await createParquetWriter(sigStream, s, { signal: ctrl.signal });
    ctrl.abort(customAbortErr);
    await assert.rejects(
      () => w3.writeColumns({ id: [1], text: ["a"] }),
      (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === customAbortErr,
    );
    assert.equal(sigStream.locked, false);
    await w3[Symbol.asyncDispose]();

    // writer.abort() must not deadlock behind a hung sink.write() promise.
    let writeEntered;
    const writeStarted = new Promise((resolve) => {
      writeEntered = resolve;
    });
    let hungAbortCalls = 0;
    let hungAbortReason = null;
    const hungSink = {
      write() {
        writeEntered();
        return new Promise(() => {});
      },
      abort(reason) {
        hungAbortCalls += 1;
        hungAbortReason = reason;
      },
    };

    const wHung = await createParquetWriter(hungSink, s, {
      compression: "uncompressed",
      chunkBytes: 64,
      maxRowGroupRows: 50,
    });
    const pendingWrite = wHung.writeColumns({
      id: new Int32Array(100),
      text: Array.from({ length: 100 }, (_, i) => `row-${i}-abcdef`),
    });
    await writeStarted;
    await wHung.abort("cancel-hung-sink");
    assert.equal(hungAbortCalls, 1);
    assert.equal(hungAbortReason, "cancel-hung-sink");
    await assert.rejects(
      () => pendingWrite,
      (err) => err instanceof ParquetError && err.code === "aborted",
    );
    assert.equal(hungAbortCalls, 1);

    // Concurrent abort() awaits an in-flight async sink.abort() triggered by failWriter.
    let releaseSlowAbort;
    let slowAbortDone = false;
    const slowAbortSink = {
      write() {
        throw new Error("write boom");
      },
      abort() {
        return new Promise((resolve) => {
          releaseSlowAbort = () => {
            slowAbortDone = true;
            resolve();
          };
        });
      },
    };

    const wSlow = await createParquetWriter(slowAbortSink, s, {
      compression: "uncompressed",
      chunkBytes: 64,
      maxRowGroupRows: 50,
    });
    const failedWrite = wSlow.writeColumns({
      id: new Int32Array(100),
      text: Array.from({ length: 100 }, (_, i) => `row-${i}-abcdef`),
    });
    while (releaseSlowAbort === undefined) {
      await new Promise((r) => setTimeout(r, 1));
    }

    let abortSettled = false;
    const concurrentAbort = wSlow.abort().then(() => {
      abortSettled = true;
    });
    await new Promise((r) => setTimeout(r, 5));
    assert.equal(abortSettled, false);

    releaseSlowAbort();
    await concurrentAbort;
    assert.equal(slowAbortDone, true);
    await assert.rejects(
      () => failedWrite,
      (err) => err instanceof ParquetError && /write boom/.test(err.message),
    );
  });

  it("unblocks stalled AsyncIterable producers and hung iterator.return() on AbortSignal and cleans listeners", async () => {
    const s = schema({ id: p.int32(), text: p.utf8() });

    // writeParquetToBuffer cleans up its AbortSignal listener even when an async iterable throws.
    let activeListeners = 0;
    const trackedCtrl = new AbortController();
    const origAdd = trackedCtrl.signal.addEventListener.bind(trackedCtrl.signal);
    const origRemove = trackedCtrl.signal.removeEventListener.bind(trackedCtrl.signal);
    trackedCtrl.signal.addEventListener = (...args) => {
      activeListeners += 1;
      return origAdd(...args);
    };
    trackedCtrl.signal.removeEventListener = (...args) => {
      activeListeners -= 1;
      return origRemove(...args);
    };

    async function* failingGen() {
      throw new Error("generator boom");
    }
    await assert.rejects(
      () => writeParquetToBuffer(s, failingGen(), { signal: trackedCtrl.signal }),
      (err) => err instanceof ParquetError && /generator boom/.test(err.message),
    );
    assert.equal(activeListeners, 0);

    // AbortSignal while AsyncIterable producer is stalled rejects immediately and releases lock.
    let producerEntered;
    const producerStalled = new Promise((resolve) => {
      producerEntered = resolve;
    });
    async function* stalledRows() {
      yield { id: 1, text: "first" };
      producerEntered();
      await new Promise(() => {});
    }

    let stalledStreamAborted = false;
    const stalledStream = new WritableStream({
      write() {},
      abort() {
        stalledStreamAborted = true;
      },
    });
    const stalledCtrl = new AbortController();
    const stalledReason = new Error("producer timed out");
    const pendingStalled = writeParquet(stalledStream, s, stalledRows(), {
      signal: stalledCtrl.signal,
    });
    await producerStalled;
    stalledCtrl.abort(stalledReason);
    await assert.rejects(
      () => pendingStalled,
      (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === stalledReason,
    );
    assert.equal(stalledStreamAborted, true);
    assert.equal(stalledStream.locked, false);

    // Cooperative custom AsyncIterable has iterator.return() invoked on AbortSignal cancellation.
    let returnInvoked = false;
    let coopEntered;
    const coopStalled = new Promise((resolve) => {
      coopEntered = resolve;
    });
    const cooperativeIterable = {
      [Symbol.asyncIterator]() {
        let count = 0;
        return {
          next() {
            count += 1;
            if (count === 1) {
              return Promise.resolve({ value: { id: 1, text: "ok" }, done: false });
            }
            coopEntered();
            return new Promise(() => {});
          },
          return() {
            returnInvoked = true;
            return Promise.resolve({ value: undefined, done: true });
          },
        };
      },
    };
    const coopCtrl = new AbortController();
    const pendingCoop = writeParquetToBuffer(s, cooperativeIterable, { signal: coopCtrl.signal });
    await coopStalled;
    coopCtrl.abort("stop-now");
    await assert.rejects(
      () => pendingCoop,
      (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "stop-now",
    );
    assert.equal(returnInvoked, true);

    // Non-Promise AsyncIterator.next() works with AbortSignal, and failed next() skips return().
    const syncNextIterable = {
      [Symbol.asyncIterator]() {
        let done = false;
        return {
          next() {
            if (done) return { value: undefined, done: true };
            done = true;
            return { value: { id: 9, text: "plain-step" }, done: false };
          },
        };
      },
    };
    const syncNextBuf = await writeParquetToBuffer(s, syncNextIterable, {
      signal: new AbortController().signal,
    });
    assert.deepEqual(await readParquetRows(syncNextBuf), [{ id: 9, text: "plain-step" }]);

    let returnCalledOnNextFail = false;
    const failingNextIterable = {
      [Symbol.asyncIterator]() {
        return {
          next() {
            return Promise.reject(new Error("next boom"));
          },
          return() {
            returnCalledOnNextFail = true;
            return Promise.resolve({ value: undefined, done: true });
          },
        };
      },
    };
    await assert.rejects(
      () => writeParquetToBuffer(s, failingNextIterable),
      (err) => err instanceof ParquetError && /next boom/.test(err.message),
    );
    assert.equal(returnCalledOnNextFail, false);

    // AbortSignal unblocks a hung iterator.return() triggered by a loop-body error and releases lock.
    let returnStarted;
    const returnEntered = new Promise((resolve) => {
      returnStarted = resolve;
    });
    const hungReturnIterable = {
      [Symbol.asyncIterator]() {
        let n = 0;
        return {
          next() {
            n += 1;
            if (n === 1) {
              return Promise.resolve({
                value: {
                  numRows: 1,
                  numColumns: 1,
                  column() {},
                  slice() {},
                  toRows() {},
                },
                done: false,
              });
            }
            return Promise.resolve({ value: undefined, done: true });
          },
          return() {
            returnStarted();
            return new Promise(() => {});
          },
        };
      },
    };

    const hungRetCtrl = new AbortController();
    const hungRetStream = new WritableStream({ write() {} });
    const pendingHungRet = writeParquet(hungRetStream, s, hungReturnIterable, {
      signal: hungRetCtrl.signal,
    });
    await returnEntered;
    hungRetCtrl.abort("unblock-return");
    await assert.rejects(
      () => pendingHungRet,
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.equal(hungRetStream.locked, false);
  });

  it("aborts unclosed writers on dispose, checks abort before packing, and closes SyncParquetScan on abort", async () => {
    const s = schema({ id: p.int32(), text: p.utf8() });

    // Disposing an unclosed writer aborts rather than writing a truncated footer.
    let disposeClosed = false;
    let disposeAborted = false;
    const disposeChunks = [];
    const wDisp = await createParquetWriter(
      {
        write(chunk) {
          disposeChunks.push(chunk.slice());
        },
        close() {
          disposeClosed = true;
        },
        abort() {
          disposeAborted = true;
        },
      },
      s,
    );
    await wDisp.writeRows([{ id: 1, text: "partial" }]);
    await wDisp[Symbol.asyncDispose]();
    assert.equal(disposeAborted, true);
    assert.equal(disposeClosed, false);
    assert.throws(
      () => readMetadataSync(concatChunks(disposeChunks)),
      (err) => err instanceof ParquetError,
    );

    // writeRows([]) on an aborted writer rejects with "aborted".
    const emptyAbortCtrl = new AbortController();
    const wEmptyAbort = await createParquetWriter({ write() {} }, s, {
      signal: emptyAbortCtrl.signal,
    });
    emptyAbortCtrl.abort("cancelled-before-empty-write");
    await assert.rejects(
      () => wEmptyAbort.writeRows([]),
      (err) => err instanceof ParquetError && err.code === "aborted",
    );

    // writeBatch() on an already-aborted writer checks abort BEFORE packing batch schema.
    const simpleSchema = schema({ id: p.int64().nullable(), label: p.string().nullable() });
    const srcBuf = writeParquetToBufferSync(simpleSchema, [
      { id: 1n, label: "a" },
      { id: 2n, label: "b" },
      { id: 3n, label: "c" },
      { id: 4n, label: "d" },
    ]);
    const batches = await readParquet(srcBuf, { batchSize: 2 });

    const preAbortCtrl = new AbortController();
    const mismatchWriter = await createParquetWriter(
      { write() {} },
      schema({ other_col: p.int32() }),
      { signal: preAbortCtrl.signal },
    );
    preAbortCtrl.abort("already cancelled");
    await assert.rejects(
      () => mismatchWriter.writeBatch(batches[0]),
      (err) =>
        err instanceof ParquetError &&
        err.code === "aborted" &&
        err.cause === "already cancelled",
    );

    // Abort mid-SyncParquetScan rejects with "aborted" and closes the scan via iterator cleanup.
    const syncAbortCtrl = new AbortController();
    let syncAbortedSink = false;
    let syncScanClosed = false;
    const sfAbort = openParquetSync(srcBuf);
    try {
      const innerScan = sfAbort.scan({ batchSize: 2 });
      const trackedScan = {
        *[Symbol.iterator]() {
          try {
            for (const b of innerScan) {
              yield b;
            }
          } finally {
            syncScanClosed = true;
            innerScan.close();
          }
        },
      };

      let writes = 0;
      await assert.rejects(
        () =>
          writeParquet(
            {
              write() {
                writes += 1;
                if (writes === 1) {
                  syncAbortCtrl.abort("stop sync batches");
                }
              },
              abort() {
                syncAbortedSink = true;
              },
            },
            simpleSchema,
            trackedScan,
            { signal: syncAbortCtrl.signal, maxRowGroupRows: 2, chunkBytes: 1 },
          ),
        (err) => err instanceof ParquetError && err.code === "aborted",
      );
      assert.equal(syncAbortedSink, true);
      assert.equal(syncScanClosed, true);
    } finally {
      sfAbort.close();
    }
  });

  it("deeply freezes schema() definitions and defensively snapshots mutable plain schemas", async () => {
    const rowSchema = schema(
      {
        id: p.int64().nullable().metadata({ source: "seq" }),
        city: p.string().nullable(),
        nested: p.struct({ tags: p.list(p.string()) }),
        attrs: p.map(p.string(), p.int32(), { entriesMetadata: { owner: "core" } }),
        cat: p.dict("int32", p.string().nullable()),
      },
      { version: "1" },
    );

    const reusableField = p.int64().metadata({ role: "pk" });
    assert.equal(Object.isFrozen(reusableField), true);
    assert.equal(Object.isFrozen(reusableField.type), true);
    assert.equal(Object.isFrozen(reusableField.fieldMetadata), true);
    assert.throws(() => {
      reusableField.type.kind = "utf8";
    }, TypeError);

    assert.equal(Object.isFrozen(rowSchema), true);
    assert.equal(Object.isFrozen(rowSchema.fields), true);
    assert.equal(Object.isFrozen(rowSchema.metadata), true);
    assert.throws(() => {
      rowSchema.fields[0].type.kind = "utf8";
    }, TypeError);
    assert.throws(() => {
      rowSchema.fields[0].metadata.source = "tampered";
    }, TypeError);
    assert.throws(() => {
      rowSchema.fields[2].type.fields[0].type.item.type.kind = "int32";
    }, TypeError);
    assert.throws(() => {
      rowSchema.fields[3].type.entriesMetadata.owner = "tampered";
    }, TypeError);
    assert.throws(() => {
      rowSchema.fields[4].type.value.kind = "int32";
    }, TypeError);

    // Plain mutable schema passed to createParquetWriter is snapshotted without freezing caller's object.
    const mutablePlain = {
      fields: [{ name: "id", type: { kind: "int32" }, nullable: false }],
    };
    const plainChunks = [];
    const plainWriter = await createParquetWriter(
      { write(chunk) { plainChunks.push(chunk.slice()); } },
      mutablePlain,
    );
    assert.equal(Object.isFrozen(mutablePlain), false);
    mutablePlain.fields[0].type.kind = "utf8";
    assert.equal(plainWriter.schema.fields[0].type.kind, "int32");
    assert.equal(Object.isFrozen(plainWriter.schema.fields[0].type), true);

    await plainWriter.writeRows([{ id: 42 }, { id: 99 }]);
    await plainWriter.close();
    assert.deepEqual(await readParquetRows(concatChunks(plainChunks)), [{ id: 42 }, { id: 99 }]);

    // Local file writer also snapshots plain mutable schemas synchronously before awaiting open.
    const tmpDir = mkdtempSync(join(tmpdir(), "par1-schema-snap-"));
    try {
      const outPath = join(tmpDir, "snap.parquet");
      const raceSchema = {
        fields: [{ name: "id", type: { kind: "int32" }, nullable: false }],
      };
      const pendingWriter = createParquetWriter(outPath, raceSchema);
      raceSchema.fields[0].type.kind = "utf8";
      const fileWriter = await pendingWriter;
      assert.equal(fileWriter.schema.fields[0].type.kind, "int32");

      await fileWriter.writeRows([{ id: 7 }]);
      await fileWriter.close();
      assert.deepEqual(await readParquetRows(outPath), [{ id: 7 }]);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("keeps streaming writers open after pre-mutation validation errors and poisons on partial chunk failure", async () => {
    for (const parallelColumns of [false, true]) {
      const decKeepSchema = schema({ id: p.int32(), d: p.decimal32(2, 0) });
      const keepChunks = [];
      let keepAbortCalls = 0;
      const keepSink = {
        write(chunk) {
          keepChunks.push(chunk.slice());
        },
        abort() {
          keepAbortCalls += 1;
        },
      };

      const keepWriter = await createParquetWriter(keepSink, decKeepSchema, {
        parallelColumns,
        maxRowGroupRows: 2,
      });
      await keepWriter.writeColumns({ id: [1], d: [10] });

      await assert.rejects(
        () => keepWriter.writeColumns({ id: [2], d: [100n] }),
        (err) => err instanceof ParquetError && err.code === "invalid-input" && /Column 'd'/.test(err.message),
      );
      assert.equal(keepAbortCalls, 0);

      await assert.rejects(
        () => keepWriter.writeColumns({ id: new Int32Array([2]), d: new Int32Array([100]) }),
        (err) => err instanceof ParquetError && err.code === "invalid-input" && /d/.test(err.message),
      );
      assert.equal(keepAbortCalls, 0);

      await keepWriter.writeColumns({ id: new Int32Array([3]), d: new Int32Array([42]) });
      await keepWriter.close();
      assert.equal(keepAbortCalls, 0);

      assert.deepEqual(
        await readParquetRows(concatChunks(keepChunks), { requestedSchema: decKeepSchema }),
        [
          { id: 1, d: "10" },
          { id: 3, d: "42" },
        ],
      );
    }

    // Failure in chunk >= 1 after earlier chunk committed poisons the writer (both native string and JS packing).
    const n = 20_000;
    const badChunkLabels = Array.from({ length: n }, (_, i) => (i === 16_389 ? 999 : `v${i}`));
    const partialWriter = await createParquetWriter({ write() {} }, schema({ s: p.utf8() }), {
      maxRowGroupRows: 16_384,
    });
    await assert.rejects(
      () => partialWriter.writeColumns({ s: badChunkLabels }),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /16389/.test(err.message),
    );
    await assert.rejects(
      () => partialWriter.close(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const badChunkInts = Array.from({ length: n }, (_, i) => (i === 17_000 ? "not-an-int" : i));
    const partialIntWriter = await createParquetWriter({ write() {} }, schema({ x: p.int32() }), {
      maxRowGroupRows: 16_384,
    });
    await assert.rejects(
      () => partialIntWriter.writeColumns({ x: badChunkInts }),
      (err) => err instanceof ParquetError && err.code === "invalid-input" && /17000/.test(err.message),
    );
    await assert.rejects(
      () => partialIntWriter.close(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("keeps metrics() and appendMetadata() non-blocking while an async write holds the native mutex", async () => {
    const asyncSchema = schema({ id: p.int32(), payload: p.utf8() });
    const nAsync = 180_000;
    const ids = new Int32Array(nAsync);
    const payloads = new Array(nAsync);

    for (let i = 0; i < nAsync; i += 1) {
      ids[i] = i;
      payloads[i] = `payload-${i}-${(i * 2654435761) >>> 0}`;
    }

    const collected = [];
    const asyncWriter = await createParquetWriter(
      { write(chunk) { collected.push(chunk); } },
      asyncSchema,
      {
        compression: "zstd",
        compressionLevel: 15,
        maxRowGroupRows: nAsync,
      },
    );

    let writeSettled = false;
    const writePromise = asyncWriter.writeColumns({ id: ids, payload: payloads }).finally(() => {
      writeSettled = true;
    });
    await new Promise((resolve) => setTimeout(resolve, 10));
    assert.equal(
      writeSettled,
      false,
      "Expected zstd level-15 encode to still be in flight on libuv worker",
    );

    const t0 = performance.now();
    const midMetrics = asyncWriter.metrics();
    asyncWriter.appendMetadata("async_key", "async_val");
    const callMs = performance.now() - t0;
    assert.equal(
      writeSettled,
      false,
      "metrics()/appendMetadata() must return while async encode is still in flight",
    );
    assert.equal(typeof midMetrics.rowsWritten, "number");
    assert.ok(
      callMs < 20,
      `Expected metrics()/appendMetadata() during active encode to stay non-blocking, took ${callMs.toFixed(2)}ms`,
    );

    await writePromise;
    await asyncWriter.close();

    const meta = readMetadataSync(concatChunks(collected));
    assert.equal(meta.keyValueMetadata["async_key"], "async_val");
  });

  it("rejects invalid writer options before opening or truncating an existing file", async () => {
    const tmpDir = mkdtempSync(join(tmpdir(), "par1-prevalidate-"));
    try {
      const targetPath = join(tmpDir, "existing.parquet");
      const sentinel = new Uint8Array([0x50, 0x41, 0x52, 0x31, 1, 2, 3, 4]);
      writeFileSync(targetPath, sentinel);

      await assert.rejects(
        () => createParquetWriter(targetPath, schema({ x: p.int32() }), { maxRowGroupRows: 0 }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      await assert.rejects(
        () =>
          createParquetWriter(targetPath, schema({ x: p.int32() }), {
            compression: "bogus-codec",
          }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      await assert.rejects(
        () =>
          createParquetWriter(targetPath, schema({ x: p.int32() }), {
            columns: { missing_col: { compression: "zstd" } },
          }),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
      assert.deepEqual(
        new Uint8Array(readFileSync(targetPath)),
        sentinel,
        "Rejected createParquetWriter options must not truncate existing file",
      );
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
