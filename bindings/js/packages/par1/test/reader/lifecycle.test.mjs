import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  ParquetError,
  col,
  createAsyncBufferSource,
  createHttpSource,
  openParquet,
  openParquetSync,
  readMetadata,
  readMetadataSync,
} from "@par1/par1/reader";
import { MISSING_PATH, SAMPLE_BYTES, SAMPLE_PATH } from "../fixtures/paths.mjs";

function assertSchemaDeeplyFrozen(s) {
  assert.equal(Object.isFrozen(s), true);
  assert.equal(Object.isFrozen(s.fields), true);
  if (s.metadata !== undefined) {
    assert.equal(Object.isFrozen(s.metadata), true);
  }

  const checkField = (f) => {
    assert.equal(Object.isFrozen(f), true);
    assert.equal(Object.isFrozen(f.type), true);
    if (f.metadata !== undefined) {
      assert.equal(Object.isFrozen(f.metadata), true);
    }

    if (f.type.kind === "struct") {
      assert.equal(Object.isFrozen(f.type.fields), true);
      for (const child of f.type.fields) checkField(child);
    } else if (
      f.type.kind === "list" ||
      f.type.kind === "large-list" ||
      f.type.kind === "list-view" ||
      f.type.kind === "large-list-view" ||
      f.type.kind === "fixed-size-list"
    ) {
      checkField(f.type.item);
    } else if (f.type.kind === "map") {
      checkField(f.type.key);
      checkField(f.type.value);
      if (f.type.entriesMetadata !== undefined) {
        assert.equal(Object.isFrozen(f.type.entriesMetadata), true);
      }
    } else if (f.type.kind === "dictionary") {
      assert.equal(Object.isFrozen(f.type.value), true);
    }
  };

  for (const f of s.fields) checkField(f);
}

describe("@par1/par1 reader lifecycle & cancellation", () => {
  it("supports synchronous in-memory openParquetSync and Disposable cleanup", () => {
    const file = openParquetSync(SAMPLE_BYTES);
    try {
      assert.equal(file.numRows, 40);
      const scan = file.scan({
        columns: ["id", "city"],
        filter: col("id").le(5),
        batchSize: 2,
      });
      try {
        const ids = [];
        for (const batch of scan) {
          for (const row of batch.rows({ int64: "number" })) {
            ids.push(row.id);
          }
        }
        assert.deepEqual(ids, [1, 2, 3, 4, 5]);
      } finally {
        scan[Symbol.dispose]();
      }

      // Direct SyncParquetScan.nextBatch() returns batches until null EOF sentinel.
      const pullScan = file.scan({ columns: ["id"], limit: 3, batchSize: 2 });
      try {
        const first = pullScan.nextBatch();
        const second = pullScan.nextBatch();
        const eof = pullScan.nextBatch();
        assert.ok(first !== null && first.numRows === 2);
        assert.ok(second !== null && second.numRows === 1);
        assert.equal(eof, null);
      } finally {
        pullScan.close();
      }
    } finally {
      file[Symbol.dispose]();
      file[Symbol.dispose]();
    }

    assert.throws(
      () => file.scan(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });

  it("propagates AbortSignal without clobbering signal.onabort and maps structured errors", async () => {
    const liveCtrl = new AbortController();
    let userAbortCalled = false;
    liveCtrl.signal.onabort = () => {
      userAbortCalled = true;
    };

    const file = await openParquet(SAMPLE_PATH, { signal: liveCtrl.signal });
    try {
      const scan = file.scan({ columns: ["id"], batchSize: 10, signal: liveCtrl.signal });
      const b1 = await scan.nextBatch();
      assert.ok(b1 !== null && b1.numRows === 10);

      liveCtrl.abort();
      assert.equal(userAbortCalled, true);
      await assert.rejects(
        () => scan.nextBatch(),
        (err) => err instanceof ParquetError && err.code === "aborted",
      );

      // Custom AbortSignal reasons (Error, string, and explicit null) surface code === "aborted" with cause preserved.
      const errReason = new Error("cancelled by user");
      const errCtrl = new AbortController();
      errCtrl.abort(errReason);
      await assert.rejects(
        () => openParquet(SAMPLE_PATH, { signal: errCtrl.signal }),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === errReason,
      );

      const strCtrl = new AbortController();
      strCtrl.abort("deadline exceeded");
      await assert.rejects(
        () => readMetadata(SAMPLE_PATH, { signal: strCtrl.signal }),
        (err) =>
          err instanceof ParquetError &&
          err.code === "aborted" &&
          err.message === "deadline exceeded" &&
          err.cause === "deadline exceeded",
      );

      const nullCtrl = new AbortController();
      nullCtrl.abort(null);
      await assert.rejects(
        () => openParquet(SAMPLE_PATH, { signal: nullCtrl.signal }),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === null,
      );

      // Direct createAsyncBufferSource.readAt respects custom AbortSignal reasons as "aborted".
      const bufSource = createAsyncBufferSource(new Blob([SAMPLE_BYTES]));
      await assert.rejects(
        () => bufSource.readAt(0, 4, strCtrl.signal),
        (err) =>
          err instanceof ParquetError &&
          err.code === "aborted" &&
          err.cause === "deadline exceeded",
      );

      // Direct createAsyncBufferSource.readAt aborts mid-flight when slice() stalls.
      const hangBufCtrl = new AbortController();
      const stallingBufSource = createAsyncBufferSource({
        byteLength: SAMPLE_BYTES.byteLength,
        slice() {
          return new Promise(() => {});
        },
      });

      const pendingReadAt = stallingBufSource.readAt(0, 4, hangBufCtrl.signal);
      setTimeout(() => hangBufCtrl.abort("slice timeout"), 10);
      await assert.rejects(
        () => pendingReadAt,
        (err) =>
          err instanceof ParquetError &&
          err.code === "aborted" &&
          err.cause === "slice timeout",
      );

      // Zero-length readSuffix and sync-aborting slice() still report "aborted".
      const emptyBlobSrc = createAsyncBufferSource(new Blob([]));
      await assert.rejects(
        () => emptyBlobSrc.readSuffix(16, strCtrl.signal),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "deadline exceeded",
      );

      const syncAbortCtrl = new AbortController();
      const syncAbortSrc = createAsyncBufferSource({
        byteLength: 16,
        slice() {
          syncAbortCtrl.abort("sync slice abort");
          throw new Error("boom during abort");
        },
      });
      await assert.rejects(
        () => syncAbortSrc.readAt(0, 4, syncAbortCtrl.signal),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "sync slice abort",
      );

      // Direct createHttpSource.readAt/readSuffix honor pre-aborted signals (even on 0-byte reads)
      // and map fetch abort rejections with custom reasons to ParquetError("aborted").
      const urlSrc = createHttpSource("https://example.test/sample.parquet", {
        byteLength: 0,
        fetch(_url, init) {
          return new Promise((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(init.signal.reason), { once: true });
          });
        },
      });
      await assert.rejects(
        () => urlSrc.readAt(0, 0, strCtrl.signal),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "deadline exceeded",
      );
      await assert.rejects(
        () => urlSrc.readSuffix(16, strCtrl.signal),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "deadline exceeded",
      );

      const midUrlCtrl = new AbortController();
      const midUrlSrc = createHttpSource("https://example.test/sample.parquet", {
        fetch(_url, init) {
          return new Promise((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(init.signal.reason), { once: true });
          });
        },
      });

      const pendingUrlRead = midUrlSrc.readAt(0, 4, midUrlCtrl.signal);
      setTimeout(() => midUrlCtrl.abort("custom fetch cancel"), 10);
      await assert.rejects(
        () => pendingUrlRead,
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "custom fetch cancel",
      );

      // Pre-aborted local scan closes its native handle so subsequent nextBatch() returns null.
      const preAbortedScan = file.scan({ signal: strCtrl.signal });
      await assert.rejects(
        () => preAbortedScan.nextBatch(),
        (err) => err instanceof ParquetError && err.code === "aborted" && err.cause === "deadline exceeded",
      );
      assert.equal(await preAbortedScan.nextBatch(), null);

      // Non-aborted AbortSignal must classify underlying I/O errors identically ("io") as no signal.
      const failingBufSrc = createAsyncBufferSource({
        byteLength: 16,
        async slice() {
          throw new Error("backend read failure");
        },
      });

      const activeCtrl = new AbortController();
      await assert.rejects(
        () => failingBufSrc.readAt(0, 4),
        (err) => err instanceof ParquetError && err.code === "io",
      );
      await assert.rejects(
        () => failingBufSrc.readAt(0, 4, activeCtrl.signal),
        (err) => err instanceof ParquetError && err.code === "io",
      );

      // Mid-fetch remote abort rejects immediately as "aborted"
      const midCtrl = new AbortController();
      const slowSource = {
        byteLength: SAMPLE_BYTES.byteLength,
        readAt(_offset, _length, sig) {
          return new Promise((_resolve, reject) => {
            sig?.addEventListener(
              "abort",
              () => reject(new TypeError("aborted network socket")),
              { once: true },
            );
          });
        },
      };

      const pendingOpen = openParquet(slowSource, { signal: midCtrl.signal });
      setTimeout(() => midCtrl.abort(), 10);
      await assert.rejects(
        () => pendingOpen,
        (err) => err instanceof ParquetError && err.code === "aborted",
      );

      await assert.rejects(
        async () => {
          const badScan = file.scan({ columns: ["does_not_exist"] });
          await badScan.nextBatch();
        },
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );
    } finally {
      await file.close();
    }

    await assert.rejects(
      () => openParquet(MISSING_PATH),
      (err) => err instanceof ParquetError && err.code === "io",
    );
  });

  it("enforces independent File -> Scan -> Batch lifetimes and deeply frozen reader schemas", async () => {
    assertSchemaDeeplyFrozen((await readMetadata(SAMPLE_PATH)).schema);
    assertSchemaDeeplyFrozen(readMetadataSync(SAMPLE_BYTES).schema);

    // Local file, in-memory buffer, and remote AsyncReadSource: closing file
    // rejects new scans while existing scans continue and batches outlive scans.
    const remoteSource = createAsyncBufferSource(new Blob([SAMPLE_BYTES]));
    for (const input of [SAMPLE_PATH, SAMPLE_BYTES, remoteSource]) {
      const file = await openParquet(input);
      assertSchemaDeeplyFrozen(file.schema);
      const scan = file.scan({ columns: ["id", "city"], batchSize: 15 });
      await file.close();

      assert.throws(
        () => file.scan(),
        (err) => err instanceof ParquetError && err.code === "invalid-input",
      );

      const keptBatches = [];
      for await (const batch of scan) {
        assertSchemaDeeplyFrozen(batch.schema);
        keptBatches.push(batch);
      }
      await scan.close();

      let total = 0;
      for (const batch of keptBatches) {
        total += batch.numRows;
        assert.equal(batch.toRows().length, batch.numRows);
        assert.equal(batch.slice(0, 1).toRows().length, Math.min(1, batch.numRows));
      }

      assert.equal(total, 40);
      assert.equal(keptBatches[0].toRows({ int64: "number" })[0].id, 1);
      assert.equal(keptBatches[0].column("city").at(1), "Busan");
    }

    // SyncParquetFile -> SyncParquetScan -> ColumnBatch independent lifetime.
    const syncFile = openParquetSync(SAMPLE_BYTES);
    assertSchemaDeeplyFrozen(syncFile.schema);
    const syncScan = syncFile.scan({ columns: ["id", "city"], batchSize: 15 });
    syncFile.close();

    assert.throws(
      () => syncFile.scan(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );

    const syncBatches = [];
    for (const batch of syncScan) {
      assertSchemaDeeplyFrozen(batch.schema);
      syncBatches.push(batch);
    }
    syncScan.close();

    assert.equal(
      syncBatches.reduce((sum, b) => sum + b.numRows, 0),
      40,
    );
    assert.equal(syncBatches[0].toRows({ int64: "number" })[0].id, 1);
    assert.equal(syncBatches[0].column("city").at(1), "Busan");
  });

  it("disposes files via explicit resource management when the runtime supports using syntax", async () => {
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    let runExplicitUsing = null;
    try {
      runExplicitUsing = new AsyncFunction(
        "openParquet",
        "openParquetSync",
        "bytes",
        `
        let closedAsync;
        {
          await using f = await openParquet(bytes);
          closedAsync = f;
        }
        let closedSync;
        {
          using sf = openParquetSync(bytes);
          closedSync = sf;
        }
        return { closedAsync, closedSync };
        `,
      );
    } catch (err) {
      if (err instanceof SyntaxError) {
        return; // Runtime does not yet support native `using` / `await using` syntax (e.g. Node 20/22).
      }
      throw err;
    }

    const { closedAsync, closedSync } = await runExplicitUsing(
      openParquet,
      openParquetSync,
      SAMPLE_BYTES,
    );
    assert.throws(
      () => closedAsync.scan(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
    assert.throws(
      () => closedSync.scan(),
      (err) => err instanceof ParquetError && err.code === "invalid-input",
    );
  });
});
