import type { CompiledFeatures } from "@par1/core";
import { createNativeLoader } from "../../../../engine/native/loader.js";
import type { NativeWriterAddon } from "../../../../engine/native/writer-types.js";

const loader = createNativeLoader({
  packageName: "@par1/writer",
  binaryPrefix: "par1-writer",
  envVars: ["PAR1_WRITER_NATIVE_LIBRARY_PATH", "NAPI_RS_NATIVE_LIBRARY_PATH"],
  fromUrl: import.meta.url,
});

export const version: () => string = loader.version;
export const compiledFeatures: () => CompiledFeatures = loader.compiledFeatures;
export const resolvePlatformTriple: () => string = loader.resolvePlatformTriple;

export function requireWriterAddon(): NativeWriterAddon {
  return loader.requireFeature<NativeWriterAddon>(
    "writer",
    (addon) => typeof addon.createFileWriter === "function",
  );
}
