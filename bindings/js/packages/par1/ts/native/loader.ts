import type { CompiledFeatures } from "@par1/core";
import { createNativeLoader } from "../../../../engine/native/loader.js";
import type { NativeReaderAddon } from "../../../../engine/native/reader-types.js";
import type { NativeWriterAddon } from "../../../../engine/native/writer-types.js";

const loader = createNativeLoader({
  packageName: "@par1/par1",
  binaryPrefix: "par1",
  envVars: ["PAR1_NATIVE_LIBRARY_PATH", "NAPI_RS_NATIVE_LIBRARY_PATH"],
  fromUrl: import.meta.url,
});

export const version: () => string = loader.version;
export const compiledFeatures: () => CompiledFeatures = loader.compiledFeatures;
export const resolvePlatformTriple: () => string = loader.resolvePlatformTriple;

export function requireReaderAddon(): NativeReaderAddon {
  return loader.requireFeature<NativeReaderAddon>(
    "reader",
    (addon) => typeof addon.openFilePath === "function",
  );
}

export function requireWriterAddon(): NativeWriterAddon {
  return loader.requireFeature<NativeWriterAddon>(
    "writer",
    (addon) => typeof addon.createFileWriter === "function",
  );
}
