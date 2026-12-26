import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  mkdirSync,
  readFileSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, resolve, sep } from "node:path";
import process from "node:process";
import { gunzipSync } from "node:zlib";

export function runCommand(cmd, args, cwd, extraOptions = {}) {
  execFileSync(cmd, args, { cwd, stdio: "inherit", ...extraOptions });
}

function readTarString(buf, start, len) {
  let end = start;
  const max = start + len;
  while (end < max && buf[end] !== 0) {
    end += 1;
  }

  return buf.subarray(start, end).toString("utf8");
}

function parsePaxHeader(data) {
  const attrs = {};
  let pos = 0;

  while (pos < data.byteLength) {
    const spaceIdx = data.indexOf(0x20, pos);
    assert.ok(spaceIdx > pos, "Malformed PAX header record (missing length delimiter)");
    const recLen = Number.parseInt(data.subarray(pos, spaceIdx).toString("ascii"), 10);
    assert.ok(
      Number.isSafeInteger(recLen) && recLen > 0 && pos + recLen <= data.byteLength,
      `Invalid PAX record length: ${recLen}`,
    );

    const record = data.subarray(spaceIdx + 1, pos + recLen).toString("utf8");
    const eqIdx = record.indexOf("=");
    if (eqIdx > 0) {
      const key = record.slice(0, eqIdx);
      const val = record.slice(eqIdx + 1).replace(/\n$/, "");
      attrs[key] = val;
    }

    pos += recLen;
  }

  return attrs;
}

export function extractTgzStripFirst(tgzPath, destDir) {
  const tar = gunzipSync(readFileSync(tgzPath));
  const destRoot = resolve(destDir);
  let offset = 0;
  let paxAttrs = null;
  let gnuLongName = null;

  while (offset + 512 <= tar.byteLength) {
    const header = tar.subarray(offset, offset + 512);
    offset += 512;
    if (header.every((b) => b === 0)) {
      break;
    }

    assert.equal(
      header[124] & 0x80,
      0,
      "Base-256 tar entry sizes are not expected in npm package tarballs",
    );

    const namePart = readTarString(header, 0, 100);
    const sizeStr = readTarString(header, 124, 12).trim();
    assert.match(sizeStr, /^[0-7]*$/, `Invalid octal tar entry size: ${JSON.stringify(sizeStr)}`);
    let size = sizeStr.length > 0 ? Number.parseInt(sizeStr, 8) : 0;
    if (paxAttrs?.size !== undefined) {
      const paxSize = Number.parseInt(paxAttrs.size, 10);
      assert.ok(
        Number.isSafeInteger(paxSize) && paxSize >= 0,
        `Invalid PAX size attribute: ${paxAttrs.size}`,
      );
      size = paxSize;
    }

    assert.ok(
      Number.isSafeInteger(size) && size >= 0 && offset + size <= tar.byteLength,
      `Truncated or invalid tar entry ${JSON.stringify(namePart)} (size=${size})`,
    );

    const typeFlag = String.fromCharCode(header[156]);
    const prefix = readTarString(header, 345, 155);
    const data = tar.subarray(offset, offset + size);
    offset += Math.ceil(size / 512) * 512;

    if (typeFlag === "x") {
      paxAttrs = parsePaxHeader(data);
      continue;
    }
    if (typeFlag === "L") {
      gnuLongName = data.toString("utf8").replace(/\0+$/, "");
      continue;
    }

    const rawName =
      paxAttrs?.path ?? gnuLongName ?? (prefix.length > 0 ? `${prefix}/${namePart}` : namePart);
    paxAttrs = null;
    gnuLongName = null;

    if (typeFlag !== "0" && typeFlag !== "\0") {
      continue;
    }

    const parts = rawName.replace(/^\.\//, "").split("/").filter(Boolean);
    if (parts.length <= 1) {
      continue;
    }

    const relPath = parts.slice(1).join("/");
    const outPath = resolve(destRoot, relPath);
    assert.ok(
      outPath.startsWith(destRoot + sep),
      `Refusing to extract tarball entry outside destination: ${rawName}`,
    );

    mkdirSync(dirname(outPath), { recursive: true });
    writeFileSync(outPath, data);
  }
}

export function packPackage(pkgDir, outTgzPath) {
  const packCmd = process.platform === "win32" ? "pnpm.cmd" : "pnpm";
  runCommand(packCmd, ["pack", "--out", outTgzPath], pkgDir, {
    shell: process.platform === "win32",
  });
}

export function stageNativeOptionalPackage({
  scopeDir,
  pkgShortName,
  triple,
  version,
  binaryPrefix,
  stagedBinaryPath,
}) {
  const binaryName = `${binaryPrefix}.${triple}.node`;
  const nativePkgDir = join(scopeDir, `${pkgShortName}-${triple}`);
  mkdirSync(nativePkgDir, { recursive: true });
  copyFileSync(stagedBinaryPath, join(nativePkgDir, binaryName));

  writeFileSync(
    join(nativePkgDir, "package.json"),
    JSON.stringify(
      {
        name: `@par1/${pkgShortName}-${triple}`,
        version,
        main: binaryName,
      },
      null,
      2,
    ),
  );

  return nativePkgDir;
}

export function linkPackageDir(sourceDir, targetDir) {
  mkdirSync(dirname(targetDir), { recursive: true });
  symlinkSync(sourceDir, targetDir, process.platform === "win32" ? "junction" : "dir");
}

export function writeConsumerTsconfig(consumerDir, typesDir) {
  writeFileSync(
    join(consumerDir, "tsconfig.json"),
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2023",
          lib: ["ES2023", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          declaration: true,
          strict: true,
          exactOptionalPropertyTypes: true,
          verbatimModuleSyntax: true,
          skipLibCheck: true,
          typeRoots: [typesDir],
          types: ["node"],
          outDir: "./out",
        },
        include: ["consumer.ts"],
      },
      null,
      2,
    ),
  );
}

/**
 * Writes a second tsconfig matching a typical strict TypeScript project where
 * `exactOptionalPropertyTypes` and `skipLibCheck` are both left at their
 * defaults (`false`), ensuring packed `.d.ts` files compile cleanly on their own.
 */
export function writeDefaultConsumerTsconfig(consumerDir, typesDir, entryFile) {
  const path = join(consumerDir, "tsconfig.default.json");
  writeFileSync(
    path,
    JSON.stringify(
      {
        compilerOptions: {
          target: "ES2023",
          lib: ["ES2023", "ESNext.Disposable"],
          module: "NodeNext",
          moduleResolution: "NodeNext",
          noEmit: true,
          strict: true,
          exactOptionalPropertyTypes: false,
          skipLibCheck: false,
          typeRoots: [typesDir],
          types: ["node"],
        },
        include: [entryFile],
      },
      null,
      2,
    ),
  );

  return path;
}

const NATIVE_OVERRIDE_ENV_KEYS = new Set([
  "NAPI_RS_NATIVE_LIBRARY_PATH",
  "PAR1_NATIVE_LIBRARY_PATH",
  "PAR1_READER_NATIVE_LIBRARY_PATH",
  "PAR1_WRITER_NATIVE_LIBRARY_PATH",
]);

export function cleanNativeOverrideEnv(baseEnv = process.env) {
  const env = { ...baseEnv };

  for (const key of Object.keys(env)) {
    if (NATIVE_OVERRIDE_ENV_KEYS.has(key.toUpperCase())) {
      delete env[key];
    }
  }

  return env;
}
