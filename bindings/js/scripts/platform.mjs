import { readFileSync } from "node:fs";
import process from "node:process";

// Intentionally mirrored in `engine/native/loader.ts` because `stage-binary.mjs`
// runs before `build:ts` generates `dist/` and npm publishes `dist/` without
// workspace scripts. Parity is asserted in `test/smoke.test.mjs`.
function detectMuslFromLines(lines) {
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

function isMuslLinux() {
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
    const report = process.report?.getReport?.();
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

export function resolveNativeTarget() {
  const { platform, arch } = process;
  if (platform === "darwin" && (arch === "arm64" || arch === "x64")) {
    return {
      libName: "libpar1_napi.dylib",
      triple: `darwin-${arch}`,
    };
  }

  if (platform === "linux" && (arch === "arm64" || arch === "x64")) {
    const libc = isMuslLinux() ? "musl" : "gnu";
    return {
      libName: "libpar1_napi.so",
      triple: `linux-${arch}-${libc}`,
    };
  }

  if (platform === "win32" && (arch === "arm64" || arch === "x64")) {
    return {
      libName: "par1_napi.dll",
      triple: `win32-${arch}-msvc`,
    };
  }

  throw new Error(`Unsupported platform/architecture: ${platform}-${arch}`);
}

export function resolvePlatformTriple() {
  return resolveNativeTarget().triple;
}
