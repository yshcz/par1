import { compiledFeatures } from "#native-loader";

export * from "../core-reexports.js";
export { compiledFeatures, version } from "#native-loader";
export {
  and,
  col,
  colFieldId,
  colLeaf,
  colPath,
  not,
  or,
  rowGroupIndex,
  rowNumber,
} from "./filter.js";
export {
  openParquet,
  openParquetSync,
  readMetadata,
  readMetadataSync,
  readParquet,
  readParquetRows,
} from "./mod.js";
export { createAsyncBufferSource, createHttpSource } from "./source.js";
export type * from "./types.js";

/** Returns `true` if the loaded native addon was compiled with the `reader` feature. */
export function isReaderAvailable(): boolean {
  return compiledFeatures().reader;
}
