import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { ParquetError, type CompiledCodec, type CompiledFeatures } from "@par1/core";
import type { NativeBaseAddon } from "./addon.js";

// Intentionally mirrored in `scripts/platform.mjs` because native staging runs
// before `build:ts` generates `dist/` and published packages ship `dist/`
// without workspace scripts. Parity is asserted in `test/smoke.test.mjs`.
function detectMuslFromLines(lines: readonly string[]): boolean | null {
  for (const line of lines) {
    if (line.includes("ld-musl-") || line.includes("libc.musl-")) {
      return true;
    }
    if (line.includes("libc.so.6") || line.includes("ld-linux-")) {
      return false;
    }
  }

  return null;
}

function isMuslLinux(): boolean {
  try {
    const maps = readFileSync("/proc/self/maps", "utf8");
    const detected = detectMuslFromLines(maps.split("\n"));
    if (detected !== null) {
      return detected;
    }
  } catch {
    // Fall back to process.report when /proc/self/maps is unreadable.
  }

  try {
    const report = (
      process as unknown as {
        report?: {
          getReport?: () => {
            header?: { glibcVersionRuntime?: string };
            sharedObjects?: readonly string[];
          };
        };
      }
    ).report?.getReport?.();

    if (report?.header?.glibcVersionRuntime) {
      return false;
    }
    if (Array.isArray(report?.sharedObjects)) {
      const detected = detectMuslFromLines(report.sharedObjects);
      if (detected !== null) {
        return detected;
      }
    }
  } catch {
    // Default to glibc when runtime inspection is restricted.
  }

  return false;
}

/** Resolves the par1 N-API platform triple for the current runtime. */
export function resolvePlatformTriple(): string {
  const { platform, arch } = process;
  if (platform === "darwin") {
    if (arch === "arm64") return "darwin-arm64";
    if (arch === "x64") return "darwin-x64";
  } else if (platform === "linux") {
    const libc = isMuslLinux() ? "musl" : "gnu";
    if (arch === "x64") return `linux-x64-${libc}`;
    if (arch === "arm64") return `linux-arm64-${libc}`;
  } else if (platform === "win32") {
    if (arch === "x64") return "win32-x64-msvc";
    if (arch === "arm64") return "win32-arm64-msvc";
  }

  throw new ParquetError(
    "not-implemented",
    `Unsupported platform/architecture for par1 native addon: ${platform}-${arch}`,
  );
}

function readFirstEnvVar(names: readonly string[]): string | undefined {
  for (const name of names) {
    try {
      const val = process.env[name];
      if (val && val.length > 0) {
        return val;
      }
    } catch {
      // Ignore restricted env access (e.g. Deno without --allow-env).
    }
  }

  return undefined;
}

function safeExists(filePath: string): boolean {
  try {
    return existsSync(filePath);
  } catch {
    return false;
  }
}

function findPackageRoot(fromUrl: string): string {
  let dir = dirname(fileURLToPath(fromUrl));
  while (true) {
    if (safeExists(join(dir, "package.json"))) {
      return dir;
    }

    const parent = dirname(dir);
    if (parent === dir) {
      return dirname(fileURLToPath(fromUrl));
    }
    dir = parent;
  }
}

export interface NativeLoaderConfig {
  readonly packageName: string;
  readonly binaryPrefix: string;
  readonly envVars: readonly string[];
  readonly fromUrl: string;
}

export interface NativeLoaderBase {
  readonly version: () => string;
  readonly compiledFeatures: () => CompiledFeatures;
  readonly requireFeature: <T extends NativeBaseAddon>(
    feature: "reader" | "writer",
    hasFeatureMethods: (addon: Record<string, unknown>) => boolean,
  ) => T;
  readonly resolvePlatformTriple: () => string;
}

/** Creates an isolated native addon loader bound to one package's binary name and optional package prefix. */
export function createNativeLoader(config: NativeLoaderConfig): NativeLoaderBase {
  let cachedAddon: NativeBaseAddon | undefined;
  let cachedFeatures: CompiledFeatures | undefined;

  function loadNativeAddon(): NativeBaseAddon {
    if (cachedAddon !== undefined) {
      return cachedAddon;
    }

    const require = createRequire(config.fromUrl);
    const overridePath = readFirstEnvVar(config.envVars);
    if (overridePath !== undefined) {
      const resolvedOverride = resolve(overridePath);
      try {
        cachedAddon = require(resolvedOverride) as NativeBaseAddon;
        return cachedAddon;
      } catch (err) {
        throw new ParquetError(
          "general",
          `Failed to load ${config.packageName} native addon from ${resolvedOverride}: ${
            err instanceof Error ? err.message : String(err)
          }`,
          { cause: err },
        );
      }
    }

    const triple = resolvePlatformTriple();
    const packageRoot = findPackageRoot(config.fromUrl);
    const localBinary = join(packageRoot, `${config.binaryPrefix}.${triple}.node`);
    const loadErrors: unknown[] = [];

    if (safeExists(localBinary)) {
      try {
        cachedAddon = require(localBinary) as NativeBaseAddon;
        return cachedAddon;
      } catch (err) {
        loadErrors.push(err);
      }
    }

    const optionalPackage = `${config.packageName}-${triple}`;
    try {
      cachedAddon = require(optionalPackage) as NativeBaseAddon;
      return cachedAddon;
    } catch (err) {
      loadErrors.push(err);
    }

    const detail = loadErrors
      .map((e) => (e instanceof Error ? e.message : String(e)))
      .join("; ");
    throw new ParquetError(
      "general",
      `Failed to load ${config.packageName} native addon for ${triple} (checked ${localBinary} and ${optionalPackage}): ${detail}`,
      { cause: loadErrors[0] },
    );
  }

  function version(): string {
    return loadNativeAddon().version();
  }

  function compiledFeatures(): CompiledFeatures {
    if (cachedFeatures !== undefined) {
      return cachedFeatures;
    }

    const raw = loadNativeAddon().compiledFeatures();
    cachedFeatures = Object.freeze({
      reader: raw.reader,
      writer: raw.writer,
      codecs: Object.freeze([...raw.codecs] as CompiledCodec[]),
    });

    return cachedFeatures;
  }

  function requireFeature<T extends NativeBaseAddon>(
    feature: "reader" | "writer",
    hasFeatureMethods: (addon: Record<string, unknown>) => boolean,
  ): T {
    const addon = loadNativeAddon();
    if (!compiledFeatures()[feature] || !hasFeatureMethods(addon as unknown as Record<string, unknown>)) {
      throw new ParquetError(
        "not-implemented",
        `The loaded ${config.packageName} native addon was compiled without the '${feature}' feature`,
      );
    }

    return addon as T;
  }

  return {
    version,
    compiledFeatures,
    requireFeature,
    resolvePlatformTriple,
  };
}
