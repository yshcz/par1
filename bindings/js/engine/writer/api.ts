import { compiledFeatures } from "#native-loader";

export * from "../core-reexports.js";
export { compiledFeatures, version } from "#native-loader";
export {
  createParquetWriter,
  withParquetWriter,
  writeParquet,
  writeParquetToBuffer,
  writeParquetToBufferSync,
} from "./mod.js";
export type * from "./types.js";

/** Returns `true` if the loaded native addon was compiled with the `writer` feature. */
export function isWriterAvailable(): boolean {
  return compiledFeatures().writer;
}
