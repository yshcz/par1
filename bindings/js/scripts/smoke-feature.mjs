import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";

const mode = process.argv[2];
const jsRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const repoRoot = resolve(jsRoot, "..", "..");
const packagesDir = join(jsRoot, "packages");
const par1Dir = join(packagesDir, "par1");
const coreDir = join(packagesDir, "core");
const readerDir = join(packagesDir, "reader");
const writerDir = join(packagesDir, "writer");
const s3Dir = join(packagesDir, "s3");
const nativeDir = join(jsRoot, "native");

function readTomlField(content, section, key) {
  const escapedSection = section.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const sectionRe = new RegExp(`^\\[${escapedSection}\\]\\s*$`, "m");
  const match = sectionRe.exec(content);
  assert.ok(match !== null, `Missing [${section}] section`);

  const rest = content.slice(match.index + match[0].length);
  const nextSection = rest.search(/^\[/m);
  const body = nextSection === -1 ? rest : rest.slice(0, nextSection);

  const keyRe = new RegExp(`^${key}\\s*=\\s*"([^"]+)"`, "m");
  const valMatch = keyRe.exec(body);
  assert.ok(valMatch !== null, `Missing ${key} in [${section}]`);
  return valMatch[1];
}

function listRelativeFiles(rootDir) {
  const out = [];

  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else {
        out.push(relative(rootDir, full).replaceAll("\\", "/"));
      }
    }
  };

  walk(rootDir);
  return out;
}

function assertExportsAndImportsExist(pkgDir, pkg) {
  for (const [subpath, target] of Object.entries(pkg.exports ?? {})) {
    for (const field of ["import", "types"]) {
      const rel = target[field];
      assert.equal(typeof rel, "string", `${pkg.name} exports[${subpath}].${field} must be a string`);
      const abs = join(pkgDir, rel);
      assert.ok(existsSync(abs), `${pkg.name} exported file missing on disk: ${abs}`);
    }
  }

  for (const [spec, target] of Object.entries(pkg.imports ?? {})) {
    for (const field of ["default", "types"]) {
      const rel = target[field];
      assert.equal(typeof rel, "string", `${pkg.name} imports[${spec}].${field} must be a string`);
      const abs = join(pkgDir, rel);
      assert.ok(existsSync(abs), `${pkg.name} subpath import target missing on disk: ${abs}`);
    }
  }
}

function checkManifest() {
  const rootCargo = readFileSync(join(repoRoot, "Cargo.toml"), "utf8");
  const nativeCargo = readFileSync(join(nativeDir, "Cargo.toml"), "utf8");

  const corePkg = JSON.parse(readFileSync(join(coreDir, "package.json"), "utf8"));
  const par1Pkg = JSON.parse(readFileSync(join(par1Dir, "package.json"), "utf8"));
  const readerPkg = JSON.parse(readFileSync(join(readerDir, "package.json"), "utf8"));
  const writerPkg = JSON.parse(readFileSync(join(writerDir, "package.json"), "utf8"));
  const s3Pkg = JSON.parse(readFileSync(join(s3Dir, "package.json"), "utf8"));

  assert.deepEqual(
    Object.keys(corePkg.dependencies ?? {}),
    [],
    "packages/core/package.json must have zero runtime dependencies",
  );

  for (const [dirName, pkg] of [
    ["par1", par1Pkg],
    ["reader", readerPkg],
    ["writer", writerPkg],
    ["s3", s3Pkg],
  ]) {
    assert.deepEqual(
      Object.keys(pkg.dependencies ?? {}),
      ["@par1/core"],
      `packages/${dirName}/package.json must depend only on @par1/core (zero external runtime dependencies)`,
    );
  }

  assert.deepEqual(
    Object.keys(s3Pkg.peerDependencies ?? {}),
    ["@aws-sdk/client-s3"],
    "packages/s3/package.json peerDependencies must contain only @aws-sdk/client-s3",
  );

  const rootEdition = readTomlField(rootCargo, "workspace.package", "edition");
  const rootMsrv = readTomlField(rootCargo, "workspace.package", "rust-version");
  const rootLicense = readTomlField(rootCargo, "workspace.package", "license");
  const nativeVersion = readTomlField(nativeCargo, "package", "version");

  // Rust workspace version is released independently; only toolchain/license
  // invariants are shared with the root Cargo workspace.
  assert.equal(readTomlField(nativeCargo, "package", "edition"), rootEdition);
  assert.equal(readTomlField(nativeCargo, "package", "rust-version"), rootMsrv);
  assert.equal(readTomlField(nativeCargo, "package", "license"), rootLicense);

  // Native engine packages move in lockstep with par1-napi; @par1/core and
  // @par1/s3 are versioned independently under semver.
  const semverRe = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
  assert.match(nativeVersion, semverRe);
  assert.match(corePkg.version, semverRe);
  assert.match(s3Pkg.version, semverRe);

  for (const pkg of [par1Pkg, readerPkg, writerPkg]) {
    assert.equal(pkg.version, nativeVersion, `${pkg.name} version must match par1-napi`);
  }

  for (const pkg of [corePkg, par1Pkg, readerPkg, writerPkg, s3Pkg]) {
    assert.equal(pkg.license, rootLicense, `${pkg.name} license must match workspace`);
  }

  // All three native packages must declare the exact same 8 target triples and
  // keep their napi manifest aligned with their runtime native loader config.
  assert.equal(par1Pkg.napi?.targets?.length, 8);
  assert.deepEqual(readerPkg.napi?.targets, par1Pkg.napi?.targets);
  assert.deepEqual(writerPkg.napi?.targets, par1Pkg.napi?.targets);

  for (const [dir, pkg, expectedBinary] of [
    [par1Dir, par1Pkg, "par1"],
    [readerDir, readerPkg, "par1-reader"],
    [writerDir, writerPkg, "par1-writer"],
  ]) {
    assert.equal(pkg.napi?.packageName, pkg.name);
    assert.equal(pkg.napi?.binaryName, expectedBinary);

    const loaderSrc = readFileSync(join(dir, "ts", "native", "loader.ts"), "utf8");
    assert.ok(
      loaderSrc.includes(`packageName: "${pkg.name}"`),
      `${pkg.name} loader.ts packageName must match napi.packageName`,
    );
    assert.ok(
      loaderSrc.includes(`binaryPrefix: "${expectedBinary}"`),
      `${pkg.name} loader.ts binaryPrefix must match napi.binaryName`,
    );
  }

  assertExportsAndImportsExist(coreDir, corePkg);
  assertExportsAndImportsExist(par1Dir, par1Pkg);
  assertExportsAndImportsExist(readerDir, readerPkg);
  assertExportsAndImportsExist(writerDir, writerPkg);
  assertExportsAndImportsExist(s3Dir, s3Pkg);

  // Confirm split packages emit zero files from the opposite domain.
  for (const rel of listRelativeFiles(join(readerDir, "dist"))) {
    assert.equal(
      rel.includes("engine/writer/") || rel.includes("writer-types"),
      false,
      `@par1/reader dist/ must not contain writer artifact ${rel}`,
    );
  }

  for (const rel of listRelativeFiles(join(writerDir, "dist"))) {
    assert.equal(
      rel.includes("engine/reader/") ||
        rel.includes("engine/data/") ||
        rel.includes("reader-types"),
      false,
      `@par1/writer dist/ must not contain reader/data artifact ${rel}`,
    );
  }

  console.log("manifest smoke ok");
}

async function loadPar1Exports() {
  const pkg = JSON.parse(readFileSync(join(par1Dir, "package.json"), "utf8"));
  const [rootMod, readerMod, writerMod] = await Promise.all([
    import(pathToFileURL(join(par1Dir, pkg.exports["."].import)).href),
    import(pathToFileURL(join(par1Dir, pkg.exports["./reader"].import)).href),
    import(pathToFileURL(join(par1Dir, pkg.exports["./writer"].import)).href),
  ]);
  return { rootMod, readerMod, writerMod };
}

async function checkReaderOnly() {
  const { rootMod, readerMod, writerMod } = await loadPar1Exports();

  assert.equal(rootMod.isReaderAvailable(), true);
  assert.equal(rootMod.isWriterAvailable(), false);
  assert.equal(readerMod.isReaderAvailable(), true);
  assert.equal(writerMod.isWriterAvailable(), false);
  assert.deepEqual(rootMod.compiledFeatures().codecs, ["snappy"]);

  assert.throws(
    () =>
      rootMod.writeParquetToBufferSync(rootMod.schema({ x: rootMod.int32() }), {
        x: new Int32Array([1]),
      }),
    (err) => err instanceof rootMod.ParquetError && err.code === "not-implemented",
  );

  const sampleBytes = new Uint8Array(
    readFileSync(join(par1Dir, "test", "fixtures", "sample.parquet")),
  );
  const meta = readerMod.readMetadataSync(sampleBytes);
  assert.equal(meta.numRows, 40);

  // sample.parquet uses zstd pages, so reading data pages under reader,snap must report unsupported-codec.
  await assert.rejects(
    () => readerMod.readParquetRows(sampleBytes),
    (err) => err instanceof rootMod.ParquetError && err.code === "unsupported-codec",
  );
  console.log("reader-only smoke ok");
}

async function checkWriterOnly() {
  const { rootMod, readerMod, writerMod } = await loadPar1Exports();

  assert.equal(rootMod.isReaderAvailable(), false);
  assert.equal(rootMod.isWriterAvailable(), true);
  assert.equal(readerMod.isReaderAvailable(), false);
  assert.equal(writerMod.isWriterAvailable(), true);
  assert.deepEqual(rootMod.compiledFeatures().codecs, ["zstd"]);

  const bytes = writerMod.writeParquetToBufferSync(
    writerMod.schema({ x: writerMod.int32() }),
    { x: new Int32Array([1, 2, 3]) },
    { compression: "zstd" },
  );
  assert.equal(new TextDecoder().decode(bytes.subarray(0, 4)), "PAR1");
  assert.equal(new TextDecoder().decode(bytes.subarray(bytes.byteLength - 4)), "PAR1");

  assert.throws(
    () => rootMod.readMetadataSync(bytes),
    (err) => err instanceof rootMod.ParquetError && err.code === "not-implemented",
  );
  console.log("writer-only smoke ok");
}

switch (mode) {
  case "manifest":
    checkManifest();
    break;
  case "reader-only":
    await checkReaderOnly();
    break;
  case "writer-only":
    await checkWriterOnly();
    break;
  default:
    console.error("Usage: node scripts/smoke-feature.mjs <manifest|reader-only|writer-only>");
    process.exit(2);
}
